# Third-party notices

DIVA is built on the work listed here. Each item keeps its own copyright and license. All of them allow free use, also
commercially.

The full license texts come with each package. The installed DIVA has them in its `licenses` folder.

- [Models](#models)
- [Main libraries](#main-libraries)
- [Slide alignment](#slide-alignment)
- [Training tools](#training-tools)
- [Other packages](#other-packages)
- [Fonts and icons](#fonts-and-icons)
- [Published methods](#published-methods)
- [Notes on some licenses](#notes-on-some-licenses)

## Models

| Model | Used for | By | License |
| --- | --- | --- | --- |
| [InstanSeg](https://github.com/instanseg/instanseg) (`brightfield_nuclei`, converted to ONNX) | Finding nuclei | Goldsborough et al. | Apache-2.0 |
| [DistillPath-IS16-HOpt0](https://huggingface.co/RamonK/DistillPath-IS16-HOpt0) (converted to ONNX) | Embeddings (Explore tab) | Kaspar, Ignatov and Boeva | Apache-2.0 |
| [test_convnext](https://huggingface.co/timm/test_convnext.r160_in1k) (its first three stages, converted to ONNX) | Tissue models | Ross Wightman | Apache-2.0 |
| [DISK](https://github.com/cvlab-epfl/disk) | Aligning slides | Tyszkiewicz, Fua and Trulls | Apache-2.0 |
| [LightGlue](https://github.com/cvg/LightGlue) (for DISK) | Aligning slides | Lindenberger, Sarlin and Pollefeys | Apache-2.0 |

InstanSeg's `brightfield_nuclei` model was trained on TNBC 2018, LyNSeC, NuInsSeg and an IHC TMA dataset (all CC BY 4.0)
and on CoNSeP (Apache-2.0).

## Main libraries

DIVA runs on [Python](https://www.python.org) 3.14 (PSF-2.0). Its installer is made with [Inno Setup](https://jrsoftware.org)
(Inno Setup License).

| Library | Used for | License |
| --- | --- | --- |
| [Qt for Python (PySide6, Shiboken6)](https://pyside.org) and [Qt](https://www.qt.io) | The interface | LGPL-3.0 |
| [OpenSlide](https://openslide.org) and [openslide-python](https://github.com/openslide/openslide-python) | Reading slides | LGPL-2.1 |
| [lamelle](https://github.com/AzAvalon/lamelle) | Reading slides | MIT or Apache-2.0 |
| [tifffile](https://github.com/cgohlke/tifffile) | Reading and writing TIFF slides | BSD-3-Clause |
| [TiffSlide](https://github.com/Bayer-Group/tiffslide) | Reading TIFF slides | BSD-3-Clause |
| [wsidicom](https://github.com/imi-bigpicture/wsidicom) | Reading DICOM slides | Apache-2.0 |
| [imagecodecs](https://github.com/cgohlke/imagecodecs) | Decoding and encoding slide tiles | BSD-3-Clause |
| [Zarr-Python](https://github.com/zarr-developers/zarr-python) | Reading OME-TIFF data | MIT |
| [Pillow](https://github.com/python-pillow/Pillow) | Images | MIT-CMU |
| [OpenCV](https://opencv.org) (with contrib modules) | Image processing | Apache-2.0 |
| [NumPy](https://numpy.org) | Numerical computing | BSD-3-Clause |
| [SciPy](https://scipy.org) | Numerical computing | BSD-3-Clause |
| [Numba](https://numba.pydata.org) | Speeding up numerical code | BSD-2-Clause |
| [Shapely](https://github.com/shapely/shapely) (with GEOS) | Annotation shapes | BSD-3-Clause (GEOS: LGPL-2.1) |
| [ONNX Runtime](https://onnxruntime.ai) with DirectML | Running models | MIT; DirectML under Microsoft's terms |
| [ONNX](https://onnx.ai) | Saving models | Apache-2.0 |
| [PyTorch](https://pytorch.org) and [torchvision](https://github.com/pytorch/vision) | Preparing models, aligning slides | BSD-3-Clause; with Intel's oneMKL and OpenMP libraries |
| [timm](https://github.com/huggingface/pytorch-image-models) | Preparing the embeddings model | Apache-2.0 |
| [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python) | The assistant, when used with Claude | Apache-2.0 |

## Slide alignment

The installed DIVA includes these. When you run DIVA from its source code, they are an optional extra.

| Library | Used for | License |
| --- | --- | --- |
| [VALIS](https://github.com/MathOnco/valis), modified (see [`tools/valis`](tools/valis/README.md)) | Aligning slides | MIT |
| [Kornia](https://github.com/kornia/kornia) and [kornia-rs](https://github.com/kornia/kornia-rs) | Matching slide features | Apache-2.0 |
| [libvips](https://www.libvips.org) (in [pyvips-binary](https://github.com/kleisauke/pyvips-binary)) and [pyvips](https://github.com/libvips/pyvips) | Reading and warping large images | LGPL-3.0-or-later (pyvips: MIT) |
| [SimpleITK](https://simpleitk.org) | Image registration | Apache-2.0 |
| [scikit-image](https://scikit-image.org) | Image processing | BSD-3-Clause |
| [scikit-learn](https://scikit-learn.org) | Clustering | BSD-3-Clause |
| [pandas](https://pandas.pydata.org) | Tables | BSD-3-Clause |
| [Matplotlib](https://matplotlib.org) | Pictures VALIS makes | PSF-based (Matplotlib license) |
| [Colour](https://www.colour-science.org) | Color conversion | BSD-3-Clause |

## Training tools

These aren't part of DIVA. DIVA downloads them when you ask for its one-time training setup, in the installer or the Train tab.

| Library | Used for | License |
| --- | --- | --- |
| [PyTorch, CUDA build](https://pytorch.org) | Training models on an NVIDIA graphics card | BSD-3-Clause; with NVIDIA libraries under [NVIDIA's terms](https://docs.nvidia.com/cuda/eula/index.html) |

## Other packages

The libraries above bring these with them.

| Package | License |
| --- | --- |
| [annotated-types](https://github.com/annotated-types/annotated-types) | MIT |
| [anyio](https://github.com/agronholm/anyio) | MIT |
| [beautifulsoup4](https://www.crummy.com/software/BeautifulSoup/bs4) | MIT |
| [bounded-pool-executor](https://github.com/mowshon/bounded_pool_executor) | MIT |
| [cachetools](https://github.com/tkem/cachetools) | MIT |
| [certifi](https://github.com/certifi/python-certifi) | MPL-2.0 |
| [cffi](https://github.com/python-cffi/cffi) | MIT-0 |
| [charset-normalizer](https://github.com/jawah/charset_normalizer) | MIT |
| [click](https://github.com/pallets/click) | BSD-3-Clause |
| [cloudpickle](https://github.com/cloudpipe/cloudpickle) | BSD-3-Clause |
| [colorama](https://github.com/tartley/colorama) | BSD-3-Clause |
| [contourpy](https://github.com/contourpy/contourpy) | BSD-3-Clause |
| [cycler](https://github.com/matplotlib/cycler) | BSD-3-Clause |
| [dicomweb-client](https://github.com/ImagingDataCommons/dicomweb-client) | MIT |
| [docstring_parser](https://github.com/rr-/docstring_parser) | MIT |
| [donfig](https://github.com/pytroll/donfig) | MIT |
| [einops](https://github.com/arogozhnikov/einops) | MIT |
| [et_xmlfile](https://foss.heptapod.net/openpyxl/et_xmlfile) | MIT |
| [filelock](https://github.com/tox-dev/filelock) | MIT |
| [flatbuffers](https://github.com/google/flatbuffers) | Apache-2.0 |
| [fonttools](https://github.com/fonttools/fonttools) | MIT |
| [fsspec](https://github.com/fsspec/filesystem_spec) | BSD-3-Clause |
| [google-crc32c](https://github.com/googleapis/python-crc32c) | Apache-2.0 |
| [h11](https://github.com/python-hyper/h11) | MIT |
| [hf-xet](https://github.com/huggingface/xet-core) | Apache-2.0 |
| [httpcore2](https://github.com/pydantic/httpx2) | BSD-3-Clause |
| [httpx2](https://github.com/pydantic/httpx2) | BSD-3-Clause |
| [huggingface_hub](https://github.com/huggingface/huggingface_hub) | Apache-2.0 |
| [idna](https://github.com/kjd/idna) | BSD-3-Clause |
| [ImageIO](https://github.com/imageio/imageio) | BSD-2-Clause |
| [Jinja2](https://github.com/pallets/jinja) | BSD-3-Clause |
| [jiter](https://github.com/pydantic/jiter) | MIT |
| [joblib](https://github.com/joblib/joblib) | BSD-3-Clause |
| [kiwisolver](https://github.com/nucleic/kiwi) | BSD-3-Clause |
| [lazy-loader](https://github.com/scientific-python/lazy-loader) | BSD-3-Clause |
| [llvmlite](https://github.com/numba/llvmlite) | BSD-2-Clause; LLVM: Apache-2.0 with LLVM exception |
| [lxml](https://github.com/lxml/lxml) | BSD-3-Clause |
| [MarkupSafe](https://github.com/pallets/markupsafe) | BSD-3-Clause |
| [marshmallow](https://github.com/marshmallow-code/marshmallow) | MIT |
| [ml_dtypes](https://github.com/jax-ml/ml_dtypes) | Apache-2.0 |
| [mpmath](https://github.com/fredrik-johansson/mpmath) | BSD-3-Clause |
| [msgspec](https://github.com/msgspec/msgspec) | BSD-3-Clause |
| [narwhals](https://github.com/narwhals-dev/narwhals) | MIT |
| [networkx](https://github.com/networkx/networkx) | BSD-3-Clause |
| [numcodecs](https://github.com/zarr-developers/numcodecs) | MIT |
| [ome-types](https://github.com/imaging-formats/ome-types) | MIT |
| [openpyxl](https://foss.heptapod.net/openpyxl/openpyxl) | MIT |
| [opentelemetry-api](https://github.com/open-telemetry/opentelemetry-python) | Apache-2.0 |
| [packaging](https://github.com/pypa/packaging) | Apache-2.0 or BSD-2-Clause |
| [pathlib_abc](https://github.com/barneygale/pathlib-abc) | PSF-2.0 |
| [pqdm](https://github.com/niedakh/pqdm) | MIT |
| [progressbar2](https://github.com/wolph/python-progressbar) | BSD-3-Clause |
| [protobuf](https://github.com/protocolbuffers/protobuf) | BSD-3-Clause |
| [psutil](https://github.com/giampaolo/psutil) | BSD-3-Clause |
| [pycparser](https://github.com/eliben/pycparser) | BSD-3-Clause |
| [pydantic](https://github.com/pydantic/pydantic) | MIT |
| [pydantic-extra-types](https://github.com/pydantic/pydantic-extra-types) | MIT |
| [pydantic_core](https://github.com/pydantic/pydantic/tree/main/pydantic-core) | MIT |
| [pydicom](https://github.com/pydicom/pydicom) | MIT |
| [pyparsing](https://github.com/pyparsing/pyparsing) | MIT |
| [python-dateutil](https://github.com/dateutil/dateutil) | Apache-2.0 or BSD-3-Clause |
| [python-utils](https://github.com/WoLpH/python-utils) | BSD-3-Clause |
| [PyYAML](https://github.com/yaml/pyyaml) | MIT |
| [requests](https://github.com/psf/requests) | Apache-2.0 |
| [retrying](https://github.com/groodt/retrying) | Apache-2.0 |
| [safetensors](https://github.com/huggingface/safetensors) | Apache-2.0 |
| [semver](https://github.com/python-semver/python-semver) | BSD-3-Clause |
| [setuptools](https://github.com/pypa/setuptools) | MIT |
| [sniffio](https://github.com/python-trio/sniffio) | MIT or Apache-2.0 |
| [soupsieve](https://github.com/facelessuser/soupsieve) | MIT |
| [sympy](https://github.com/sympy/sympy) | BSD-3-Clause |
| [threadpoolctl](https://github.com/joblib/threadpoolctl) | BSD-3-Clause |
| [tomli_w](https://github.com/hukkin/tomli-w) | MIT |
| [tqdm](https://github.com/tqdm/tqdm) | MPL-2.0 and MIT |
| [truststore](https://github.com/sethmlarson/truststore) | MIT |
| [typing-inspection](https://github.com/pydantic/typing-inspection) | MIT |
| [typing_extensions](https://github.com/python/typing_extensions) | PSF-2.0 |
| [tzdata](https://github.com/python/tzdata) | Apache-2.0 |
| [universal_pathlib](https://github.com/fsspec/universal_pathlib) | MIT |
| [urllib3](https://github.com/urllib3/urllib3) | MIT |
| [weightedstats](https://github.com/tinybike/weightedstats) | MIT |
| [xsdata](https://github.com/tefra/xsdata) | MIT |

## Fonts and icons

| Asset | License |
| --- | --- |
| [Inter](https://rsms.me/inter/), by The Inter Project Authors | [SIL Open Font License 1.1](workbench/assets/fonts/Inter-OFL-LICENSE.txt) |
| [Lucide](https://lucide.dev) icons, by Lucide Contributors (some modified) | [ISC](workbench/assets/icons/LICENSE-lucide.txt) |

## Published methods

If you publish results made with one of these, please cite its paper.

| Used for | Paper |
| --- | --- |
| Finding nuclei | Goldsborough et al. (2024). [InstanSeg](https://arxiv.org/abs/2408.15954) |
| Embeddings | Kaspar, Ignatov and Boeva (2026). [DistillPath](https://arxiv.org/abs/2608.17872) |
| Aligning slides | Gatenbee et al. (2023). [Virtual alignment of pathology image series for multi-gigapixel whole slide images](https://doi.org/10.1038/s41467-023-40218-9) |
| Matching features (aligning slides) | Tyszkiewicz, Fua and Trulls (2020). [DISK](https://arxiv.org/abs/2006.13566); Lindenberger, Sarlin and Pollefeys (2023). [LightGlue](https://arxiv.org/abs/2306.13643) |
| The wand's edges | Levin, Lischinski and Weiss (2008). [A Closed-Form Solution to Natural Image Matting](https://doi.org/10.1109/TPAMI.2007.1177) |

## Notes on some licenses

- **LGPL libraries** (Qt and PySide6, OpenSlide, libvips, GEOS): DIVA uses them unmodified, as separate files that you can
  replace with your own builds. Their source code is at [code.qt.io](https://code.qt.io), [openslide.org](https://openslide.org),
  [libvips-packaging](https://github.com/kleisauke/libvips-packaging) and [libgeos.org](https://libgeos.org). libvips has other
  libraries built in, listed in [its own notices](https://github.com/kleisauke/libvips-packaging/blob/main/THIRD-PARTY-NOTICES.md).
  setuptools includes [autocommand](https://github.com/Lucretiel/autocommand) (LGPL-3.0), unmodified and as source code.
- **MPL-2.0 packages** (certifi, part of tqdm): used unmodified. Their source code is at the links above.
- **DirectML** is part of ONNX Runtime's Windows build and is distributed under the
  [Microsoft DirectX Machine Learning license terms](https://www.nuget.org/packages/Microsoft.AI.DirectML/1.15.4/License),
  for use on Windows.
- **Microsoft's Visual C++ runtime** comes with the installed DIVA as unmodified files, under
  [Microsoft's terms for redistributable files](https://learn.microsoft.com/en-us/visualstudio/releases/2022/redistribution).
- **Intel's oneMKL and OpenMP libraries**, part of PyTorch, are under the
  [Intel Simplified Software License](https://www.intel.com/content/www/us/en/developer/articles/license/end-user-license-agreement.html).
- **VALIS** is modified: the parts whose licenses don't allow free commercial use (SuperPoint, SuperGlue) or that are GPL
  (Bio-Formats, the .czi reader) are removed.
