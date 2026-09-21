"""
Entrypoint principal para el Worker GPU de NOTAIO.
Ejecuta el bucle de cola modularizado desde el paquete worker.
"""
import sys

# Asegurar encoding UTF-8 en stdout/stderr para entornos Windows/Linux
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from worker.main import run_worker_loop

if __name__ == "__main__":
    try:
        run_worker_loop()
    except KeyboardInterrupt:
        print("\n🛑 Worker detenido manualmente.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error fatal en el worker: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)