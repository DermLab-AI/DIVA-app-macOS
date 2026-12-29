# The models that come with DIVA

| File | What it is | License |
| --- | --- | --- |
| `instanseg_brightfield_nuclei.onnx` | Finds nuclei: the network of [InstanSeg](https://github.com/instanseg/instanseg)'s `brightfield_nuclei` model (release instanseg_models_v0.1.1, Goldsborough et al. 2024, [arXiv 2408.15954](https://arxiv.org/abs/2408.15954)), for H&E and IHC at 0.5 µm per pixel. DIVA keeps each nucleus's center (`workbench/nuclei.py`). Made by `tools/make_instanseg_onnx.py`. | Apache-2.0. Trained on TNBC 2018, LyNSeC, NuInsSeg and an IHC TMA dataset (CC BY 4.0) and CoNSeP (Apache-2.0) |
| `tiny_convnext_encoder.onnx` | The area models' encoder: the first three stages of timm's [`test_convnext.r160_in1k`](https://huggingface.co/timm/test_convnext.r160_in1k) (ImageNet-1k, trained by Ross Wightman). Made by `tools/make_tiny_encoder.py`. | Apache-2.0 |

The installer adds two more. When you run DIVA from its source code, it downloads them the first time they are needed.

| File | What it is | License |
| --- | --- | --- |
| `distillpath-is16-hopt0.onnx` | Embeddings: [DistillPath-IS16-HOpt0](https://huggingface.co/RamonK/DistillPath-IS16-HOpt0) (Kaspar, Ignatov and Boeva 2026, [arXiv 2608.17872](https://arxiv.org/abs/2608.17872)) | Apache-2.0 |
| `torch/hub/checkpoints/` | Aligning slides: [DISK](https://github.com/cvlab-epfl/disk) (`depth-save.pth`) and [LightGlue](https://github.com/cvg/LightGlue) for DISK (`disk_lightglue_v0-1_arxiv-pth`) | Apache-2.0 |
