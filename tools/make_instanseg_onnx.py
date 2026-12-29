"""Make workbench/assets/models/instanseg_brightfield_nuclei.onnx from InstanSeg's released brightfield_nuclei model:
its network (fcn) only, any size that is a multiple of 16; DIVA finds the nuclei's centers from its seed map itself.
Needs PyTorch (the training environment, .venv-train).

    .venv-train\Scripts\python tools\make_instanseg_onnx.py <folder with instanseg.pt> [output.onnx]

The model: https://github.com/instanseg/instanseg/releases/download/instanseg_models_v0.1.1/brightfield_nuclei.zip
(Apache-2.0; see its brightfield_nuclei_README.md for the training data's licenses)."""
import sys
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")
src = Path(sys.argv[1])
dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "workbench" / "assets" /     "models" / "instanseg_brightfield_nuclei.onnx"
m = torch.jit.load(str(src / "instanseg.pt"), map_location="cpu").eval()
torch.onnx.export(m.fcn, torch.zeros(1, 3, 256, 256), str(dst), input_names=["x"], output_names=["y"],
                  dynamic_axes={"x": {2: "h", 3: "w"}, "y": {2: "h", 3: "w"}}, opset_version=17, dynamo=False)
print("written", dst)
