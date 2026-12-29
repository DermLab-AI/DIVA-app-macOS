"""Make DIVA's tiny tissue encoder: timm's test_convnext (ImageNet-1k, Apache-2.0, Ross Wightman), its first
three stages, frozen, exported to ONNX with the ImageNet normalization built in.

Input "x": (1, 3, H, W) float32 RGB in 0..1 (H, W multiples of 16). Outputs "f4", "f8", "f16": feature maps at
1/4, 1/8 and 1/16 of the input (24, 32 and 48 channels). Needs PyTorch and timm (only to run this script).

    .venv\Scripts\python tools\make_tiny_encoder.py"""
from pathlib import Path

import timm
import torch

OUT = Path(__file__).resolve().parents[1] / "workbench" / "assets" / "models" / "tiny_convnext_encoder.onnx"


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = timm.create_model("test_convnext.r160_in1k", pretrained=True, features_only=True,
                                     out_indices=(0, 1, 2))
        cfg = self.net.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))

    def forward(self, x):
        return tuple(self.net((x - self.mean) / self.std))


def main():
    enc = Encoder().eval()
    print("parameters:", sum(p.numel() for p in enc.parameters()))
    x = torch.rand(1, 3, 256, 320)
    with torch.no_grad():
        ref = enc(x)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(enc, x, str(OUT), input_names=["x"], output_names=["f4", "f8", "f16"],
                      dynamic_axes={"x": {2: "h", 3: "w"}, "f4": {2: "h4", 3: "w4"}, "f8": {2: "h8", 3: "w8"},
                                    "f16": {2: "h16", 3: "w16"}}, opset_version=17, dynamo=False)
    import numpy as np
    import onnxruntime as ort
    s = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    out = s.run(None, {"x": x.numpy()})
    print("shapes:", [o.shape for o in out], "max diff:", max(float(np.abs(o - r.numpy()).max()) for o, r in zip(out, ref)))
    print("saved", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
