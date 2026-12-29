# Sample slides for the tests

The slides aren't part of this repository. To run the tests, download the ones below into these folders. They are public test
data and keep their own licenses.

- **OpenSlide test data:** <https://openslide.cs.cmu.edu/download/openslide-testdata/> (OpenSlide project, Carnegie Mellon
  University)
- **OME-TIFF samples:**
  <https://downloads.openmicroscopy.org/images/OME-TIFF/2016-06/sub-resolutions/Brightfield/> (OME Consortium)

DIVA shows whatever is in this folder as *Sample slides* the first time it starts with a new library.

| Folder | Slide | Source | License |
| --- | --- | --- | --- |
| `svs` | CMU-1-Small-Region.svs | OpenSlide `Aperio/` | CC0 |
| `svs` | CMU-1.svs | OpenSlide `Aperio/` | CC0 |
| `svs` | CMU-3.svs | OpenSlide `Aperio/` | CC0 |
| `svs` | JP2K-33003-1.svs | OpenSlide `Aperio/` | Free to use and distribute, with or without modification |
| `dicom` | 3DHISTECH-1/ | OpenSlide `DICOM/3DHISTECH-1.zip` (credit: 3DHISTECH) | CC0 |
| `dicom` | Hamamatsu-2/ | OpenSlide `DICOM/Hamamatsu-2.zip` (credit: Hamamatsu) | CC0 |
| `dicom` | JP2K-33003-1-v2/ | OpenSlide `DICOM/JP2K-33003-1-v2.zip` | Free to use and distribute, with or without modification |
| `dicom` | Leica-4/ | OpenSlide `DICOM/Leica-4.zip` (credit: Leica) | CC0 |
| `ome-tiff` | Leica-1.ome.tiff | OME `Leica-1/Leica-1.ome.tiff` | CC BY 4.0, © OME Consortium |
| `ome-tiff` | Leica-2.ome.tiff | OME `Leica-2/Leica-2.ome.tiff` | CC BY 4.0, © OME Consortium |
| `other-formats` | CMU-1.ndpi | OpenSlide `Hamamatsu/` | CC0 |
| `other-formats` | Hamamatsu-2.ndpi | OpenSlide `Hamamatsu/` | CC0 |
| `other-formats` | CMU-1.tiff | OpenSlide `Generic-TIFF/` | CC0 |
| `other-formats` | Leica-1.scn | OpenSlide `Leica/` (credit: Yves Sucaet) | Free to use and distribute |
| `other-formats` | Philips-1.tiff | OpenSlide `Philips-TIFF/` (CAMELYON16; credit: Computational Pathology Group, Radboud University Medical Center) | CC0 |
| `other-formats` | CMU-1-Saved-1_2.mrxs and its folder | OpenSlide `Mirax/` | CC0 |
| `unsupported` | Ventana-1.bif | OpenSlide `Ventana/` (credit: PathAI) | CC0 |

DIVA opens `Ventana-1.bif` too. Its folder is called `unsupported` because OpenSlide can't.
