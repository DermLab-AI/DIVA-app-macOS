# DIVA on Apple silicon

## Install the standalone app

The disk image targets Apple silicon and macOS 15 or later. The packaged build was tested on macOS 26.6.2. It includes Python, the analysis models and a public sample slide.

1. [Download the DIVA disk image](https://github.com/DermLab-AI/DIVA-app-macOS/releases/download/v1.2.0-macos.2/DIVA-1.2.0-arm64-Immix.dmg), open it and drag **DIVA** to **Applications**.
2. Eject the image. Open **DIVA** from Applications.
3. Choose **Help → Guided demo** to explore the sample.

### First launch

The app inside `DIVA-1.2.0-arm64-Immix.dmg` is signed with the Developer ID of **IMMIX CONCEPTS, LLC**. The disk image itself is unsigned. Apple hasn’t notarized this build, so macOS may block it on first launch. Check the [release and SHA-256 checksum](https://github.com/DermLab-AI/DIVA-app-macOS/releases/tag/v1.2.0-macos.2) and review [Apple’s guidance on opening downloaded apps](https://support.apple.com/en-us/102445). Only open software you trust. You can also [build DIVA from source](../tools/installer/macos/README.md).

The app uses `~/Documents/DIVA` for the regular library. The guided demo uses `~/Library/Application Support/DIVA/Demo`. Launch errors go to `~/Library/Logs/DIVA/launch.log`.

## Open the source checkout

Double-click **DIVA Demo.app** in the checkout for a guided tour. **DIVA.app** starts the regular workbench. Both launchers use the adjacent Python environment, so keep them with the checkout. You can make a Finder alias for either one.

The regular library lives in `~/Documents/DIVA`. The demo keeps its database, edits, analyses, preferences and logs in `.local/Demo` inside the checkout. Both libraries reference the same public sample files. Keep the checkout at its current path so the virtual environment and slide references stay valid.

## Try the demo

| View | What to look for |
| --- | --- |
| **1 Slide** | Drag the CMU tissue section to pan and scroll to zoom. Click Slide again to fit the original image. |
| **2 Tissue** | The mask separates stained tissue from background. The Review tab reports the measured area. |
| **3 Nuclei** | A close-up shows InstanSeg candidate centers. Review lists individual scores and lets you export a CSV. |
| **4 Feature map** | PCA colors show similarities between patches in the DistillPath feature space. The colors have no diagnostic meaning. |

The first selection of an analysis starts a local DIVA job. Later selections reuse the saved result. Use **Jobs** for progress and **Review** to inspect saved runs. This is a software demonstration on a public sample. It does not establish detection accuracy or clinical validity.

### Optional local assistant

In **Explore → LLM assistant**, try asking “Which menu opens Keyboard shortcuts?” With the public slide visible, choose **Attach view** and ask about the colors in the sample. Keep **Include database** off when you only need the visible image.

For a local Ollama installation, choose **Edit → Preferences**, then **Custom**, enter `http://127.0.0.1:11434/v1` and select an installed model. This Mac was tested with `qwen3-vl:8b-instruct`. The demo and regular app keep separate assistant preferences and Mac Keychain entries.

## Install from a fresh checkout

Tested on Apple silicon with macOS 26.6.2, Python 3.14.7 and Qt 6.12.1. With Python 3.14 on your path, open Terminal in the repository and run the following.

```sh
tools/setup_macos.sh
open "DIVA Demo.app"
```

The script installs the local environment, applies the [upstream VALIS patch](../tools/valis/README.md), verifies the CMU slide and alignment model downloads, exports the DistillPath backbone and creates the launchers. Internet access is required for setup. The prepared tour runs locally. The optional assistant uses the configured provider and stores saved keys in macOS Keychain.

For the full regression set, run `tools/setup_macos.sh --samples` before creating a library. Allow about 7 GB for the environment, models and sample files, plus temporary test output. The source list and credits are in [SOURCES.md](../data/sample-slides/SOURCES.md). DIVA indexes sample slides when creating a library. Use **File → Add slides** to add new samples to an existing library.

## Mac controls and hardware

- Use **⌘F** to search, **⌘Z** to undo, **⇧⌘Z** to redo, **⌘J** for jobs and **⌘W** to close the current slide. Some upstream labels use Ctrl for Command and Alt for Option. Use **fn + Delete** for forward delete.
- Apple Metal through PyTorch MPS supports deep area training and cell phenotyping. ONNX inference runs on the CPU. The Windows DirectML and CUDA paths are separate.
- DIVA bundles its own compatibility changes for VALIS 1.2.0. Its unmodified package metadata still flags omitted dependencies and different NumPy, OpenCV and MarkupSafe versions in `pip check`. Use the alignment suite to verify the patched integration.
- The launchers are local wrappers. They are neither signed nor packaged for redistribution. If Finder cannot start one, check `.local/launch.log` or `.local/demo-launch.log`, or run the corresponding command below from the checkout.

```sh
.venv/bin/python -m workbench
.venv/bin/python -m workbench --demo
.venv/bin/python tests/run.py demo
.venv/bin/python tests/run.py all
```
