"""Train the phenotype CNN on Apple Metal or CUDA."""
import base64
import io
import json
from pathlib import Path
import sys
import traceback

import numpy as np

from . import phenotype

NO_CUDA = "Training needs an NVIDIA GPU with CUDA"


def _send(**event):
    print(json.dumps(event), flush=True)


def _device(classes):
    import torch

    metal = sys.platform == "darwin" and torch.backends.mps.is_available()
    if not metal and not torch.cuda.is_available():
        raise RuntimeError("Training needs Apple Metal (MPS) or CUDA")
    try:
        device = torch.device("mps" if metal else "cuda")
        probe = phenotype.network(classes).to(device)
        x = torch.zeros((1, 3, phenotype.PATCH, phenotype.PATCH), device=device)
        probe(x).sum().backward()
        if metal:
            torch.mps.synchronize()
            return device, "Apple Metal (MPS)"
        torch.cuda.synchronize(device)
        return device, f"CUDA ({torch.cuda.get_device_name(device)})"
    except (RuntimeError, AssertionError) as e:
        if metal:
            _send(note=f"MPS probe failed: {e}")
            raise RuntimeError("Apple Metal training unavailable") from e
        _send(note=f"CUDA probe failed: {e}")
        raise RuntimeError(NO_CUDA) from e


def main(folder):
    stop, cancel = folder / "stop", folder / "cancel"
    if cancel.exists():
        raise InterruptedError
    with np.load(folder / "samples.npz", allow_pickle=False) as z:
        classes = tuple(z["classes"].tolist())
        samples = [z[key] for key in ("patches", "labels", "counts", "val_patches", "val_labels", "slides")]
        initial = {key[5:]: z[key] for key in z.files if key.startswith("head.")}
    if cancel.exists():
        raise InterruptedError
    device, name = _device(len(classes))
    if cancel.exists():
        raise InterruptedError
    _send(device=name)

    def on_epoch(epoch, _epochs, loss, val_loss, scores, classifier):
        buf = io.BytesIO()
        np.savez(buf, **classifier.weights())
        _send(epoch=epoch, loss=loss, val_loss=val_loss, scores=scores,
              head=base64.b64encode(buf.getvalue()).decode("ascii"))
        return stop.exists()

    phenotype.fit_samples(classes, *samples, device=device, initial=initial or None,
                          cancel=cancel.exists, on_epoch=on_epoch)


if __name__ == "__main__":
    try:
        main(Path(sys.argv[1]))
    except InterruptedError:
        _send(error="Canceled")
        sys.exit(1)
    except Exception as exc:
        _send(error=str(exc) or type(exc).__name__, trace=traceback.format_exc()[-6000:])
        sys.exit(1)
