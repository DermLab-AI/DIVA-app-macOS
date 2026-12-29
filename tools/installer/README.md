# The Windows installer

`build.py` collects everything DIVA needs into `build\DIVA`: Python, the packages, the models and the license texts. It checks
that folder, then packs it into `dist\DIVA-Setup-<version>.exe`.

You need:

- DIVA's environment (`.venv`) with the alignment packages, as in the [main README](../../README.md).
- The embeddings and alignment models. DIVA downloads them the first time you make embeddings and align slides.
- [Inno Setup](https://jrsoftware.org/isdl.php) 7.
- The [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) (x64).

```powershell
.venv\Scripts\python tools\installer\build.py
```

The installer comes out at about 465 MB, and DIVA takes 1.8 GB once installed.

You can also run one step at a time: `build.py stage`, `build.py check` or `build.py pack`.

**What `check` looks for:** every library finds the libraries it needs on a computer with nothing but Windows, and nothing from the
building computer is in the folder.

**What the installer does:** it installs for one person, without administrator rights, in `%LOCALAPPDATA%\Programs\DIVA`. Updating
replaces DIVA's files and keeps the training tools. Uninstalling removes both. Neither touches `Documents\DIVA`.

**Model training** (PyTorch, 2.6 GB) has a page of its own: DIVA only, or DIVA with model training, which is grayed out without
an NVIDIA card. When chosen, the installer runs `workbench/training_tools.py` once DIVA is in place, shows how far it is, and
offers to skip it. If it fails, DIVA is still installed, and the Train tab offers it again. An update keeps it.

It isn't signed, so Windows warns about it. The `.sha256` file next to it lets people check that their download is complete.
