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

# Parche PyTorch 2.6+ para deserialización segura de checkpoints en Pyannote / WhisperX
try:
    import torch
    from torch.serialization import add_safe_globals
    from torch.torch_version import TorchVersion
    add_safe_globals([TorchVersion])
    try:
        import pyannote.audio.core.task
        add_safe_globals([pyannote.audio.core.task.Specifications])
    except Exception:
        pass

    if not getattr(torch, "_notaio_patched", False):
        _orig_torch_load = torch.load

        def _safe_torch_load(*args, **kwargs):
            kwargs["weights_only"] = False
            return _orig_torch_load(*args, **kwargs)

        torch.load = _safe_torch_load
        torch._notaio_patched = True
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