# DIVA's changes to VALIS

[VALIS](https://github.com/MathOnco/valis) (MIT, Gatenbee et al. 2023) aligns serial sections. DIVA runs version 1.2.0 in a
separate process (`workbench/align_worker.py`), with DIVA's own Python.

`patch_valis.py` turns a fresh VALIS 1.2.0 into the version DIVA uses. It edits the installed files, so run it once after
installing VALIS (the commands are in the [main README](../../README.md)). To run it again, reinstall VALIS first.

## What it changes

The script's opening text lists every change. In short:

- **Fixes accuracy.** Slides with the same file name no longer get mixed up. Points, images and deformation fields are scaled the
  same way, pyramid levels are placed where the scanner put them, and tissue is no longer dropped from the masks.
- **Handles missing tissue.** Tissue that only one slide has no longer stretches the other.
- **Handles mirrored slides**, and mirror checks with more than two slides.
- **Works with current libraries:** Python 3.14, NumPy 2, OpenCV 5 and scikit-image 0.26.
- **Reads slides through DIVA's readers,** so every format DIVA opens can be aligned, DICOM folders included.
- **Removes parts that aren't free for commercial use, or are GPL:** SuperPoint and SuperGlue, Bio-Formats with its Java bridge,
  and the `.czi` reader. VALIS uses DISK and LightGlue instead, which are its defaults.

`pip check` reports VALIS's original version limits and the removed packages. That's expected.

## How accurate it is

The table gives the distance still left between matching tissue, in µm (median). It was measured on about 80 tissue patches that
the alignment never saw. All pairs are public test slides.

| Slides | Rigid (move and turn) | Final result |
| --- | --- | --- |
| CMU-1.svs and CMU-1.ndpi: the same glass on two scanners | 4.5 | 0.8 |
| CMU-1.svs and CMU-1-Saved-1_2.mrxs: a third scanner, turned 90° | 3.8 | 1.1 |

A nucleus is about 10 µm across. Real serial sections differ in their tissue, so expect larger errors there. DIVA measures the
error the same way after every alignment and shows it in the report.

## The other scripts

- `register_test.py` aligns slides outside DIVA and saves VALIS's own result.
- `export_tissue_pts.py` and `true_error.py` measure the error of such a result, as in the table.
