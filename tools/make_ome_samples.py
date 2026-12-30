"""Make two OME-TIFF test pyramids from public scanner images if the OME server is unavailable.

Run from the repo root. Reads Leica-1 (credit: Yves Sucaet) and Hamamatsu-2
scans in data/sample-slides/other-formats and preserves their pixel sizes.
The files are conversions, distinct from the OME Consortium's samples.
"""
from pathlib import Path

import numpy as np
import openslide
import tifffile
from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "data" / "sample-slides"


def make(source):
    src = ROOT / "other-formats" / source
    dest = ROOT / "ome-tiff" / (source + ".ome.tiff")
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    tmp = dest.with_suffix(".part")
    with openslide.OpenSlide(src) as slide:
        props = slide.properties
        mpp = float(props[openslide.PROPERTY_NAME_MPP_X])
        mag = int(props[openslide.PROPERTY_NAME_OBJECTIVE_POWER])
        w, h = slide.dimensions
        bounds = [int(props.get("openslide.bounds-" + key, default))
                  for key, default in zip(("x", "y", "width", "height"), (0, 0, w, h))]
        x, y, w, h = bounds
        # Crop to the central field without changing the native pixel grid.
        side = min(24576, w, h) // 512 * 512
        x, y = x + (w-side)//2, y + (h-side)//2
        print(src.name, side, mpp, mag, flush=True)
        def rgb(factor):
            level = slide.get_best_level_for_downsample(factor)
            ds = slide.level_downsamples[level]
            n = side // factor
            size = round(side / ds)
            img = slide.read_region((x, y), level, (size, size)).convert("RGB")
            return np.asarray(img.resize((n, n), Image.Resampling.BOX))
        def tiles():
            for row in range(0, side, 512):
                for col in range(0, side, 512):
                    yield np.asarray(slide.read_region((x + col, y + row), 0, (512, 512)).convert("RGB"))
        xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
<Instrument ID="Instrument:0"><Objective ID="Objective:0" NominalMagnification="{mag}"/></Instrument>
<Image ID="Image:0" Name="{source}"><InstrumentRef ID="Instrument:0"/><ObjectiveSettings ID="Objective:0"/>
<Pixels ID="Pixels:0" Type="uint8" DimensionOrder="XYCZT" SizeX="{side}" SizeY="{side}"
 SizeC="3" SizeZ="1" SizeT="1" PhysicalSizeX="{mpp}" PhysicalSizeY="{mpp}" Interleaved="true">
<Channel ID="Channel:0:0" SamplesPerPixel="3"><LightPath/></Channel><TiffData IFD="0" PlaneCount="1"/>
</Pixels></Image></OME>"""
        with tifffile.TiffWriter(tmp, bigtiff=True) as out:
            opts = dict(photometric="rgb", compression="jpeg", metadata=None)
            out.write(tiles(), tile=(512,512), shape=(side,side,3), dtype="u1",
                      subifds=4, description=xml, **opts)
            for f in (2,4,8,16):
                storage = dict(tile=(256,256)) if f < 8 else dict(rowsperstrip=1)
                out.write(rgb(f), subfiletype=1, **storage, **opts)
    with tifffile.TiffFile(tmp) as tif:
        assert tif.is_ome and len(tif.series[0].levels) == 5
    tmp.rename(dest)
    print(dest.name, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    for name in ("Leica-1.scn", "Hamamatsu-2.ndpi"):
        make(name)
