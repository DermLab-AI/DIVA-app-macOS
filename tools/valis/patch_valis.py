"""Turns a fresh install of VALIS 1.2.0 (valis-wsi, MIT) in DIVA's environment into DIVA's version: fixed, on Python 3.14
(numpy 2, OpenCV 5), with every part that isn't free for commercial use deleted from the code. Run once after
installing VALIS (to run it again, reinstall VALIS first: it edits the installed files):

    .venv\\Scripts\\python -m pip install --force-reinstall --no-deps valis-wsi==1.2.0
    .venv\\Scripts\\python tools\\valis\\patch_valis.py

Fixes:
1. Slides with the same name in different formats or folders (CMU-1.svs and CMU-1.ndpi): VALIS filed each slide's
   reader under its name without the extension, so one replaced the other and a slide was registered against itself.
   Readers are filed under the full path.
2. The rigid step crops each image to its tissue with a fractional box; pyvips cuts whole pixels, but the fraction
   was added back to every keypoint (up to a pixel of the crop image, about 41 µm on CMU-1). Cut and kept whole.
3. Putting keypoints back into the uncropped image multiplied (x, y) points by a (row, col) scale (a 0.1% scale
   error on CMU-1). (x, y) now.
4. OpenCV 5 moved BRISK, KAZE and AKAZE into cv2.xfeatures2d.
5. numpy 2: np.array(..., copy=False) raises when a copy is needed (warping points given as a list).
6. fastcluster (no Python 3.14 build): SciPy's linkage, the same single-linkage clustering.
7. Telling OME-TIFFs apart searched the whole path for ".ome" with an unescaped dot, so any file in a folder like
   "ome-tiff" or "check-ome" was taken for one. The file name now has to end in .ome.tif(f).
8. The chosen reference was looked up by the slide's name without extension, which several files can share: the
   rigid and non-rigid steps each took the closest match, so they could pick different references. By the unique
   names now.
9. Pixel positions: points were scaled between image sizes by pixel corners (x * s) while images resize by pixel
   centers ((x + 0.5) * s - 0.5), so each slide's points were off by half a pixel of the small working image
   (10-20 µm), canceling only between slides facing the same way. Points, rigid keypoints, image resizing and
   deformation-field scaling now all use centers.
10. Pyramid levels were all resized onto the whole slide, as if stretched to fit (as libvips builds them). OpenSlide
   formats (Aperio, MIRAX ...) start each level at the frame's corner at OpenSlide's downsample instead, running a
   little past or short of the far edge (16 level-0 px on a cropped .mrxs level). Each level is now scaled by its
   reader's downsample (warp_tools.level_to_shape; OpenSlideReader.level_downsample_xy, else level-0 / level size).
11. The size of the images prepared for non-rigid came back as (width, height) where (rows, cols) is used: every
   slide was read squeezed one way and stretched the other.
12. The box non-rigid works in was cut from the images rounded up, from the mask truncated, and its deformation field
   put back truncated: up to a field cell apart. Whole pixels from the start.
13. Tissue masks lost whole pieces: the "not very colorful" filter scored each region by its single most colorful
   pixel and always split the scores in two (multi-Otsu), so with only tissue present it still dropped some (CMU-1.svs:
   2 of 4 pieces; a re-saved copy: a different 2). Each region is scored by its median color and dropped only when
   under half the most colorful region's score.
14. Mirrored slides (check_for_reflections): keypoints were flipped inside the tissue crop, then the transform
   flipped about the whole image (off by the crop's distance from center), and check_M compared the flipped points,
   so it threw the transform away (identity). Flipped once, in the whole image.
15. scikit-image 0.26 refuses an (x, y) scale in SimilarityTransform: the default overlap crop crashed the rigid step
   (register() returned nothing). AffineTransform, which takes (x, y), there and in get_warp_map.
16. Missing tissue: non-rigid stretched one slide's tissue to cover tissue only the other slide has (an edge torn or
   trimmed off: remaining tissue next to it hundreds of µm off). Tissue with no tissue on the other slide nearby is
   painted as background for non-rigid (each pair), so it can't pull; its movement is then filled in smoothly from
   the matched tissue around it (inpainting the deformation there, what VALIS's unfinished clean_dxdy aimed at).
   "Tissue" comes from each slide's own mask, made from its color image and warped like its non-rigid image, so a
   stain difference (H&E against IHC) isn't taken for missing tissue.
17. Mirror checking with more than two slides crashed the rigid step: the neighbor's keypoints, moved into its
   aligned frame, can land outside its image, which kornia's LightGlue refuses. Only keypoints inside are matched.
18. Micro-registration warped every slide's image by the last slide's non-rigid field (a variable left over from a
   loop), not its own: slides went in without their non-rigid, which was measured again and added on top (doubled).
19. Micro-registration picked its own reference (the middle slide, aligned serially) unless both were given again,
   mixing references with the main registration. It now uses the main registration's, by unique name (as fix 8).

Deleted (licenses that don't allow free commercial use, or that pulled such code in):
- Magic Leap's SuperPoint and SuperGlue (academic / non-commercial research only): valis/superglue_models (code and
  weights), SuperPointFD, SuperGlueMatcher and the "superglue" match filter. VALIS's default is DISK + LightGlue.
- Java and Bio-Formats (GPL; Java and Bio-Formats were fetched on demand through scyjava, jgo and cjdk): the JVM
  start / stop functions, BioFormatsSlideReader, the Bio-Formats format list and every fallback to Bio-Formats.
- The Zeiss .czi reader (CziJpgxrReader), whose library aicspylibczi is GPL-3.0.
The OME pixel-type helpers VALIS uses to write OME-TIFF had Bio-Formats names (bf_dtype ...): renamed ome_... .

Added, since the libvips in pyvips-binary has no OpenSlide and Bio-Formats (which read both) is gone:
- OpenSlideReader: scanner slides and DICOM folders, read as DIVA reads them, in OpenSlide's interface: lamelle
  through DIVA's wrapper (workbench.slides._LamelleSlide), else DIVA's other readers, OpenSlide only as the last
  resort; cropped to the scanned area they report (.mrxs, .scn); reader.origin_xy is the crop's corner in level 0.
  DIVA's project folder must be importable.
- OmeTiffReader: OME-TIFFs holding several images (macro overview plus scan, several scanned regions), through
  tifffile (BSD) with imagecodecs (BSD) and zarr (MIT); one image (series) at a time, by default the largest.
- Both hand a big region (a whole full-resolution level, when writing aligned slides) to libvips through a raw file
  in the temporary folder, read in strips, never all in memory: it held the level two or three times over (CMU-1.ndpi
  level 0: 8 GB each) and ran out of memory.
"""
import ast
import importlib.util
import re
import shutil
import sys
from pathlib import Path

FORBIDDEN = re.compile(r"(?i)bio-?formats|\bbf_|_bf\b|BF_(?!PROCESSOR)|jpype|scyjava|javabridge|\bjvm\b|jgo\b|cjdk|"
                       r"superpoint|superglue|magic ?leap|\bczi|aicspylibczi|fastcluster")

OPENSLIDE_READER = '''

BIG_VIPS_PX = 64 * 1024 * 1024      # regions bigger than this go to libvips through a file on disk, not memory


def _vips_by_strips(read, w, h):
    """A pyvips image of a w x h region, read in strips by `read(y, rows)` (uint8, rows x w [x bands]) into a raw file
    in the temporary folder that libvips maps rather than holds: a whole slide level (several GB, several copies on
    the way) never sits in memory. The file stays until the temporary folder is cleared (it is mapped while used)."""
    import tempfile
    import threading
    from concurrent.futures import ThreadPoolExecutor
    first = np.asarray(read(0, min(h, 1)))
    bands = 1 if first.ndim == 2 else first.shape[2]
    rows = max(1, (64 << 20) // max(1, w * 4))
    fd, f = tempfile.mkstemp(prefix="valis_level_", suffix=".raw")
    os.close(fd)
    lock = threading.Lock()
    with open(f, "r+b") as out:
        out.truncate(w * h * bands)

        def strip(y):
            a = np.ascontiguousarray(np.asarray(read(y, min(rows, h - y)), np.uint8))
            with lock:
                out.seek(y * w * bands)
                out.write(a.tobytes())

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(strip, range(0, h, rows)))
    img = pyvips.Image.rawload(f, w, h, bands)
    return img.copy(interpretation="srgb" if bands >= 3 else "b-w")


def _to_vips(reader, level, xywh):
    """slide2vips for the readers below: small regions through memory, big ones by strips."""
    w, h = reader.metadata.slide_dimensions[level]
    x, y, rw, rh = (0, 0, int(w), int(h)) if xywh is None else [int(v) for v in xywh]
    if rw * rh <= BIG_VIPS_PX:
        return slide_tools.numpy2vips(reader.slide2image(level, (x, y, rw, rh)))
    return _vips_by_strips(lambda yy, n: reader.slide2image(level, (x, y + yy, rw, n)), rw, rh)

def _open_slide(path):
    """The slide in OpenSlide's interface, read the way DIVA reads it: lamelle through DIVA's wrapper
    (workbench.slides._LamelleSlide: GIL-free, every scanner format and DICOM folders, coarse levels placed
    exactly on level 0), else DIVA's other readers (workbench.slides.RealSlide: tifffile, wsidicom ...), and
    OpenSlide itself only when neither opens the file. DIVA's project folder must be importable (the worker
    is started from it)."""
    errors = []
    try:
        from workbench.slides import _LamelleSlide
        return _LamelleSlide(path)
    except Exception as e:
        errors.append(f"lamelle: {e}")
    try:
        from workbench.slides import RealSlide
        slide = RealSlide(path)
        osr = slide.open()
        if osr is not None:
            osr.diva_slide = slide              # keeps the slide object (its readers) alive with the handle
            return osr
        errors.append(f"DIVA: {slide.error}")
    except Exception as e:
        errors.append(f"DIVA: {e}")
    try:
        return openslide.OpenSlide(path)        # last resort
    except Exception as e:
        errors.append(f"OpenSlide: {e}")
    raise RuntimeError(f"{path}: can't be opened ({'; '.join(errors)})")


def _flavor(src_f):
    """lamelle's name for the slide's format (the same names as OpenSlide's detect_format), or None."""
    try:
        import lamelle
        return lamelle.Engine().open(str(src_f)).info.flavor
    except Exception:
        return None


def check_to_use_openslide_python(src_f):
    """Whether the slide is a scanner slide for OpenSlideReader: a DICOM folder, or a file lamelle (or, if lamelle
    can't open it, OpenSlide) recognises as a scanner format; plain and OME-TIFFs go to libvips / tifffile."""
    if os.path.isdir(src_f):
        return True
    flavor = _flavor(src_f)
    if flavor is not None:
        return flavor not in ("generic-tiff", "ome-tiff")
    try:
        vendor = openslide.OpenSlide.detect_format(str(src_f))
    except Exception:
        return False
    return vendor is not None and vendor != "generic-tiff"


class OpenSlideReader(SlideReader):
    """Read slides through DIVA's readers (OpenSlide's interface; see _open_slide), cropped to the scanned area they
    report (openslide.bounds-*: MIRAX,
    Leica ...; else the whole frame), so VALIS's small working images aren't mostly empty glass. `origin_xy` is the
    crop's corner in DIVA's level-0 frame: add it to VALIS's coordinates to get DIVA's. Transparent pixels
    (outside the scanned area) are read as white glass.
    """

    def __init__(self, src_f, *args, **kwargs):
        super().__init__(src_f, *args, **kwargs)
        self.slide = _open_slide(self.src_f)
        p = self.slide.properties
        W, H = self.slide.dimensions
        b = [p.get(f"openslide.bounds-{k}") for k in ("x", "y", "width", "height")]
        x, y, w, h = [int(v) for v in b] if all(b) else (0, 0, W, H)
        self.origin_xy = np.array([x, y])
        self.size_wh = np.array([w, h])
        self.metadata = self.create_metadata()

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("slide", None)        # an open file can't be pickled: reopened on load
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.slide = _open_slide(self.src_f)

    def create_metadata(self):
        meta = MetaData(f"{valtils.get_name(self.src_f)}_Series(0)", OPENSLIDE_RDR)
        meta.is_rgb = True
        meta.n_channels = 3
        meta.channel_names = None
        if self.origin_xy.any() or (self.size_wh != self.slide.dimensions).any():
            # a crop: each level read from the crop's corner, as far as the crop reaches
            meta.slide_dimensions = np.array([np.ceil(self.size_wh / ds).astype(int)
                                              for ds in self.slide.level_downsamples])
        else:
            meta.slide_dimensions = np.array([list(d) for d in self.slide.level_dimensions])
        props = self.slide.properties
        mpp_x = props.get(openslide.PROPERTY_NAME_MPP_X)
        mpp_y = props.get(openslide.PROPERTY_NAME_MPP_Y, mpp_x)
        if mpp_x:
            meta.pixel_physical_size_xyu = [float(mpp_x), float(mpp_y), MICRON_UNIT]
        else:
            meta.pixel_physical_size_xyu = [1, 1, PIXEL_UNIT]
        meta.ome_datatype = "uint8"
        meta.ome_pixel_type = slide_tools.OME_DTYPE_PIXEL_TYPE["uint8"]
        meta.is_little_endian = sys.byteorder.startswith("l")
        meta.optimal_tile_wh = 1024
        return meta

    def level_downsample_xy(self, level):
        """OpenSlide's downsample of `level` (its level pixels start at the frame's corner), for both axes."""
        ds = float(self.slide.level_downsamples[level])
        return ds, ds

    def slide2image(self, level=0, xywh=None, *args, **kwargs):
        """RGB uint8 array of `level`, or of the region `xywh` given in that level's pixels (of the crop)."""
        w, h = self.metadata.slide_dimensions[level]
        x, y, rw, rh = (0, 0, w, h) if xywh is None else [int(v) for v in xywh]
        ds = self.slide.level_downsamples[level]
        x0, y0 = self.origin_xy
        rgba = np.asarray(self.slide.read_region((x0 + int(round(x * ds)), y0 + int(round(y * ds))), level,
                                                 (int(rw), int(rh))))
        rgb = rgba[..., :3].copy()
        rgb[rgba[..., 3] == 0] = 255
        return rgb

    def slide2vips(self, level=0, xywh=None, *args, **kwargs):
        return _to_vips(self, level, xywh)


class OmeTiffReader(SlideReader):
    """Read one image (series) of an OME-TIFF that holds several (a macro overview plus the scan, several scanned
    regions ...), which libvips can't, with tifffile: pyramid levels and regions through zarr, so only what is
    asked for is decoded. `series` is the image's index in the file; by default the largest image.
    """

    def __init__(self, src_f, series=None, *args, **kwargs):
        super().__init__(src_f, *args, **kwargs)
        with tifffile.TiffFile(self.src_f) as tif:
            sizes = [int(np.prod(s.shape)) for s in tif.series]
        self.series = int(np.argmax(sizes)) if series is None else int(series)
        self.metadata = self.create_metadata()

    def create_metadata(self):
        with tifffile.TiffFile(self.src_f) as tif:
            s = tif.series[self.series]
            axes = s.axes
            level_shapes = [lv.shape for lv in s.levels]
            dtype = np.dtype(s.dtype)
            page = s.pages[0]
            tile_wh = int(getattr(page, "tilewidth", 0) or 0)
            xml = tif.ome_metadata
        name = f"{os.path.split(self.src_f)[1]}_Series({self.series})"
        meta = MetaData(name, TIFFFILE_RDR, series=self.series)
        if xml:
            try:
                meta = metadata_from_xml(xml=xml, name=name, server=TIFFFILE_RDR, series=self.series, metadata=meta)
            except Exception as e:
                valtils.print_warning(f"Could not read the OME-XML of {name}: {e}")
        y, x = axes.index("Y"), axes.index("X")
        meta.slide_dimensions = np.array([[shp[x], shp[y]] for shp in level_shapes])
        n_samples = level_shapes[0][axes.index("S")] if "S" in axes else 1
        n_c = level_shapes[0][axes.index("C")] if "C" in axes else 1
        meta.n_channels = n_samples * n_c
        meta.is_rgb = n_samples == 3 and n_c == 1 and dtype == np.uint8
        if meta.is_rgb:
            meta.channel_names = None
        elif not meta.channel_names or len(meta.channel_names) != meta.n_channels:
            meta.channel_names = get_default_channel_names(meta.n_channels, src_f=self.src_f)
        if not meta.pixel_physical_size_xyu:
            meta.pixel_physical_size_xyu = [1, 1, PIXEL_UNIT]
        meta.ome_datatype = slide_tools.NUMPY_FORMAT_OME_DTYPE[str(dtype)]
        meta.ome_pixel_type = slide_tools.OME_DTYPE_PIXEL_TYPE[meta.ome_datatype]
        meta.is_little_endian = sys.byteorder.startswith("l")
        meta.optimal_tile_wh = tile_wh or 1024
        return meta

    def slide2image(self, level=0, xywh=None, *args, **kwargs):
        """(rows, cols, channels) array of `level`, or of the region `xywh` given in that level's pixels; a
        single channel comes back as (rows, cols). Other axes (Z, T) at their first index."""
        w, h = self.metadata.slide_dimensions[level]
        x, y, rw, rh = (0, 0, w, h) if xywh is None else [int(v) for v in xywh]
        with tifffile.TiffFile(self.src_f) as tif:
            s = tif.series[self.series]
            axes = s.levels[level].axes
            arr = zarr.open(s.aszarr(level=level), mode="r")
            index = tuple(slice(y, y + rh) if a == "Y" else slice(x, x + rw) if a == "X" else
                          slice(None) if a in "SC" else 0 for a in axes)
            img = np.asarray(arr[index])
        kept = [a for a in axes if a in "YXSC"]
        order = [kept.index("Y"), kept.index("X")] + [i for i, a in enumerate(kept) if a in "SC"]
        img = np.transpose(img, order)
        img = img.reshape(img.shape[0], img.shape[1], -1)
        return img[..., 0] if img.shape[2] == 1 else img

    def slide2vips(self, level=0, xywh=None, *args, **kwargs):
        return _to_vips(self, level, xywh)

'''

GET_SLIDE_READER_BODY = '''    if f_extension in ALL_OPENSLIDE_READABLE_FORMATS and check_to_use_openslide_python(src_f):
        return OpenSlideReader

    is_ome_tiff = check_is_ome(src_f)
    is_tiff = re.search(".tif*", f_extension) is not None and not is_ome_tiff
    is_flattened_tiff = False
    if is_tiff:
        is_flattened_tiff = check_flattened_pyramid_tiff(src_f)[0]

    one_series = True
    if is_ome_tiff:
        ome_obj = get_ome_obj(src_f)
        one_series = len(ome_obj.images) <= 1

    # OME-TIFFs holding several images: libvips reads only single-image ones
    if is_ome_tiff and (not one_series or series not in [0, None]):
        return OmeTiffReader

    can_use_vips = check_to_use_vips(src_f)
    can_use_openslide = check_to_use_openslide(src_f) # Checks openslide is installed

    # Give preference to vips/openslide since it will be fastest
    if (can_use_vips or can_use_openslide) and one_series and series in [0, None] and not is_flattened_tiff:
        return VipsSlideReader

    if is_flattened_tiff:
        return FlattenedPyramidReader

'''

UNMATCHED_TISSUE = '''BLANK_UNMATCHED_TOL = 0.002   # DIVA: tissue this close (fraction of the image size) to tissue on the other image counts as matched


def _tissue_mask(img):
    """Tissue in one of VALIS's processed images (dark background, bright tissue): above Otsu, closed, holes filled,
    specks dropped. Precise outlines, but stain-dependent."""
    from scipy import ndimage as ndi
    t = img > filters.threshold_otsu(img)
    t = ndi.binary_fill_holes(ndi.binary_closing(ndi.binary_opening(t, iterations=1), iterations=3))
    lab, n = ndi.label(t)
    if n:
        sizes = ndi.sum(t, lab, range(1, n + 1))
        t = np.isin(lab, 1 + np.flatnonzero(sizes >= 0.0005 * t.size))
    return t


def _blank_unmatched(moving, fixed, tissue=None, tol_frac=BLANK_UNMATCHED_TOL):
    """DIVA: tissue on only one of the two images is painted as background before non-rigid, so it can't pull: no
    stretching of tissue to cover tissue the other slide doesn't have (missing, torn off). Where: the processed
    images' tissue (precise outlines) says one slide has tissue the other hasn't (none within `tol_frac` of the image
    size, then grown right up to the other's tissue edge), AND the other slide's own tissue mask (`tissue`: from its
    colour image, warped like the images, stain-independent) agrees it has none there; a stain difference alone
    paints nothing. Without `tissue` nothing is painted. Returns the images and the painted area. Arrays only (the
    tiled registrar for very large images doesn't get it)."""
    from scipy import ndimage as ndi
    if tissue is None or tol_frac <= 0 or not isinstance(moving, np.ndarray) or moving.ndim != 2 or fixed.ndim != 2:
        return moving, fixed, None
    cm, cf = (ndi.binary_fill_holes(np.asarray(t) > 0) for t in tissue)   # colour outlines run a little wide: veto only well inside them
    if cm.shape != moving.shape or cf.shape != fixed.shape:
        return moving, fixed, None
    tm, tf = _tissue_mask(moving), _tissue_mask(fixed)
    tol = max(2, int(round(tol_frac * max(moving.shape))))
    cm, cf = ndi.binary_erosion(cm, iterations=2 * tol), ndi.binary_erosion(cf, iterations=2 * tol)
    only_m = ndi.binary_propagation(tm & ~ndi.binary_dilation(tf, iterations=tol), mask=tm & ~tf) & ~cf
    only_f = ndi.binary_propagation(tf & ~ndi.binary_dilation(tm, iterations=tol), mask=tf & ~tm) & ~cm
    moving, fixed = moving.copy(), fixed.copy()
    if only_m.any():
        moving[only_m] = np.median(moving[~tm]) if (~tm).any() else 0
    if only_f.any():
        fixed[only_f] = np.median(fixed[~tf]) if (~tf).any() else 0
    return moving, fixed, only_m | only_f


def _fill_unmatched(bk_dxdy, painted):
    """DIVA: the deformation where tissue was painted out, filled in smoothly from the matched tissue around it."""
    if painted is None or not painted.any():
        return bk_dxdy
    m = painted.astype(np.uint8) * 255
    return np.array([cv2.inpaint(np.asarray(d, np.float32), m, 3, cv2.INPAINT_NS) for d in bk_dxdy[:2]])


'''

# (file, old, new, how many times old must appear); old may be a regex when the entry says so
EDITS = [
    # 17. reflection check: the neighbour's keypoints moved into its aligned frame can fall outside its image, which
    # kornia's LightGlue refuses (more than two slides); only those inside are matched
    ("serial_rigid.py", "            dst_xy = warp_tools.warp_xy(prev_img_obj.kp_pos_xy, prev_M)\n",
     "            dst_xy = warp_tools.warp_xy(prev_img_obj.kp_pos_xy, prev_M)\n"
     "            _inside = np.all((dst_xy >= 0) & (dst_xy <= np.array(prev_img_obj.padded_shape_rc[::-1]) - 1), axis=1)  # DIVA fix 17\n"
     "            dst_xy, prev_desc = dst_xy[_inside], prev_img_obj.desc[_inside]\n", 1),
    ("serial_rigid.py", "img2=prev_warped, desc2=prev_img_obj.desc, kp2_xy=dst_xy,",
     "img2=prev_warped, desc2=prev_desc, kp2_xy=dst_xy,", 1),
    # 18. micro-registration: after normalising, every image was warped by `dxdy` left over from the loop before (the
    # last slide's field), not its own: slides went in without their non-rigid, which was then measured and added again
    ("registration.py", "                processed_warped_img = warp_tools.warp_img(img=normed_img, M=slide_obj.M,\n"
     "                    bk_dxdy=dxdy,\n",
     "                processed_warped_img = warp_tools.warp_img(img=normed_img, M=slide_obj.M,\n"
     "                    bk_dxdy=slide_obj.bk_dxdy if updating_non_rigid else None,  # DIVA fix 18: its own field\n", 1),
    # 19. micro-registration chose its own reference (middle slide, serial) unless told again; the main one now, by name
    ("registration.py", "reference_img_f=None, align_to_reference=False, mask=None, tile_wh=DEFAULT_NR_TILE_WH):",
     "reference_img_f=None, align_to_reference=None, mask=None, tile_wh=DEFAULT_NR_TILE_WH):", 1),
    ("registration.py", "                                                               reference_img_f=reference_img_f,\n"
     "                                                               mask=non_rigid_reg_mask,\n"
     "                                                               align_to_reference=align_to_reference,\n",
     "                                                               reference_img_f=None if (reference_img_f or self.reference_img_f) is None else self.get_slide(reference_img_f or self.reference_img_f).name + \".png\",  # DIVA fix 19\n"
     "                                                               mask=non_rigid_reg_mask,\n"
     "                                                               align_to_reference=self.align_to_reference if align_to_reference is None else align_to_reference,  # DIVA fix 19\n", 1),
    # 16. unmatched tissue (see UNMATCHED_TISSUE)
    ("non_rigid_registrars.py", "class NonRigidRegistrar(object):", UNMATCHED_TISSUE + "class NonRigidRegistrar(object):", 1),
    ("non_rigid_registrars.py", "        bk_dxdy = self.calc(moving_img=masked_moving,\n",
     "        _t = kwargs.pop(\"diva_tissue\", None)  # DIVA fix 16: each slide's own tissue mask, cut like the images\n"
     "        _t = None if _t is None or _t[0] is None or _t[1] is None else [np.asarray(t)[min_r:max_r, min_c:max_c] for t in _t]\n"
     "        masked_moving, masked_fixed, _painted = _blank_unmatched(masked_moving, masked_fixed, _t)  # DIVA fix 16\n"
     "        bk_dxdy = self.calc(moving_img=masked_moving,\n", 1),
    # 16 (plumbing): a tissue mask per slide from its colour image (VALIS's own masks are boxes), warped like each
    # slide's non-rigid image, handed to each pair's non-rigid registration
    ("registration.py", "DEFAULT_MAX_MICRO_REG_SIZE = 4096\n",
     "DEFAULT_MAX_MICRO_REG_SIZE = 4096\n\n\n"
     "def _diva_tissue_mask(slide_obj, img):\n"
     "    \"\"\"DIVA fix 16: tissue in `img`, the slide's own colour image (brightfield: VALIS's colour-based tissue\n"
     "    detector; fluorescence: its multichannel one), not the processed image, so stains don't change it. None if it\n"
     "    fails.\"\"\"\n"
     "    try:\n"
     "        img = warp_tools.vips2numpy(img) if isinstance(img, pyvips.Image) else np.asarray(img)\n"
     "        if slide_obj.img_type == slide_tools.IHC_NAME and img.ndim == 3 and img.shape[2] >= 3:\n"
     "            m = preprocessing.entropy_mask(img[..., :3])\n"
     "        else:\n"
     "            m = preprocessing.create_tissue_mask_from_multichannel(img)[0]\n"
     "        return (np.asarray(m) > 0).astype(np.uint8) * 255\n"
     "    except Exception as e:\n"
     "        valtils.print_warning(f\"No tissue mask for {slide_obj.name} ({e}): missing tissue not handled for it\")\n"
     "        return None\n", 1),
    ("registration.py", "        img_names_list = [None] * self.size\n",
     "        img_names_list = [None] * self.size\n        diva_tissue_list = [None] * self.size  # DIVA fix 16\n", 1),
    ("registration.py", "            slide_mask_list[slide_obj.stack_idx] = slide_mask\n",
     "            slide_mask_list[slide_obj.stack_idx] = slide_mask\n"
     "            _tm = None if use_tiler else _diva_tissue_mask(slide_obj, img_to_warp)  # DIVA fix 16: from this same image\n"
     "            if _tm is not None:\n"
     "                _tm = warp_tools.warp_img(img=warp_tools.numpy2vips(_tm), M=slide_obj.M, bk_dxdy=dxdy,\n"
     "                    transformation_src_shape_rc=slide_obj.processed_img_shape_rc,\n"
     "                    transformation_dst_shape_rc=slide_obj.reg_img_shape_rc,\n"
     "                    out_shape_rc=full_out_shape, bbox_xywh=mask_bbox_xywh, interp_method=\"nearest\")\n"
     "                diva_tissue_list[slide_obj.stack_idx] = warp_tools.vips2numpy(_tm) if isinstance(_tm, pyvips.Image) else np.asarray(_tm)\n", 1),
    ("registration.py", "                    serial_non_rigid.IMG_NAME_KEY: img_names_list\n",
     "                    serial_non_rigid.IMG_NAME_KEY: img_names_list,\n"
     "                    \"diva_tissue_list\": diva_tissue_list  # DIVA fix 16\n", 1),
    ("serial_non_rigid.py", "                                    mask=mask)\n",
     "                                    mask=mask)\n"
     "            nr_obj.diva_tissue = self.src.get(\"diva_tissue_list\", [None] * (i + 1))[i] if isinstance(self.src, dict) else None  # DIVA fix 16\n", 1),
    ("serial_non_rigid.py", "            updated_dxdy = moving_obj.calc_deformation(registered_fixed_image=fixed_obj.registered_img,\n",
     "            moving_obj.diva_fixed_tissue = getattr(fixed_obj, \"diva_tissue\", None)  # DIVA fix 16\n"
     "            updated_dxdy = moving_obj.calc_deformation(registered_fixed_image=fixed_obj.registered_img,\n", 1),
    ("serial_non_rigid.py", "            moving_obj.calc_deformation(ref_img,\n",
     "            moving_obj.diva_fixed_tissue = getattr(ref_nr_obj, \"diva_tissue\", None)  # DIVA fix 16\n"
     "            moving_obj.calc_deformation(ref_img,\n", 1),
    ("serial_non_rigid.py", "        xy_args = {\"moving_xy\": moving_xy, \"fixed_xy\": fixed_xy}\n",
     "        xy_args = {\"moving_xy\": moving_xy, \"fixed_xy\": fixed_xy}\n"
     "        if type(non_rigid_reg_obj).register is non_rigid_registrars.NonRigidRegistrar.register:  # DIVA fix 16\n"
     "            _tm = getattr(self, \"diva_tissue\", None)\n"
     "            if _tm is not None and for_reg_dxdy is not None:\n"
     "                _tm = warp_tools.warp_img(_tm, bk_dxdy=for_reg_dxdy, interp_method=\"nearest\")\n"
     "            xy_args[\"diva_tissue\"] = (_tm, getattr(self, \"diva_fixed_tissue\", None))\n", 1),
    ("non_rigid_registrars.py", "                            mask=mask, **kwargs)\n\n        if mask is not None:\n            bk_dx = np.zeros(self.shape)\n",
     "                            mask=mask, **kwargs)\n        bk_dxdy = _fill_unmatched(bk_dxdy, _painted)  # DIVA fix 16\n\n"
     "        if mask is not None:\n            bk_dx = np.zeros(self.shape)\n", 1),
    # ---- fixes
    ("registration.py", "            named_reader_dict[slide_name] = slide_reader\n\n        return named_reader_dict",
     "            named_reader_dict[slide_f] = slide_reader     # DIVA fix: by path, not name\n\n"
     "        return named_reader_dict", 1),
    ("registration.py", "            slide_name = valtils.get_name(f)\n            reader = named_reader_dict[slide_name]",
     "            reader = named_reader_dict[f]                 # DIVA fix: by path, not name", 1),
    ("registration.py", "        crop_bbox = mask_bbox*crop_s\n        cropped_vips = img_to_crop.extract_area(*crop_bbox)",
     "        crop_bbox = mask_bbox*crop_s\n"
     "        _x0, _y0 = np.floor(crop_bbox[0:2]).astype(int)     # DIVA fix: whole pixels, as pyvips cuts\n"
     "        _w = min(int(round(crop_bbox[2])), img_to_crop.width - _x0)\n"
     "        _h = min(int(round(crop_bbox[3])), img_to_crop.height - _y0)\n"
     "        crop_bbox = np.array([_x0, _y0, _w, _h])\n"
     "        cropped_vips = img_to_crop.extract_area(*crop_bbox)", 1),
    ("registration.py",
     "            s = np.array(slide_obj.processed_img_shape_rc)/np.array(slide_obj.uncropped_processed_img_shape_rc)\n",
     "            s = (np.array(slide_obj.processed_img_shape_rc)/np.array(slide_obj.uncropped_processed_img_shape_rc))[::-1]"
     "  # DIVA fix: (x, y)\n", 1),
    ("registration.py",
     "            prev_s = np.array(prev_slide_obj.processed_img_shape_rc)/np.array(prev_slide_obj.uncropped_processed_img_shape_rc)\n",
     "            prev_s = (np.array(prev_slide_obj.processed_img_shape_rc)/np.array(prev_slide_obj.uncropped_processed_img_shape_rc))[::-1]"
     "  # DIVA fix: (x, y)\n", 1),
    ("registration.py", "                                        reference_img_f=self.reference_img_f,\n"
     "                                        name=self.name,",
     "                                        reference_img_f=None if self.reference_img_f is None else\n"
     "                                        self.get_slide(self.reference_img_f).name + \".png\",  # DIVA fix: unique name\n"
     "                                        name=self.name,", 1),
    ("registration.py", "                                                           valis_obj=self,\n"
     "                                                           **self.rigid_reg_kwargs)",
     "                                                           valis_obj=self,\n"
     "                                                           **{**self.rigid_reg_kwargs, REF_IMG_KEY:  # DIVA fix: unique name\n"
     "                                                              None if self.reference_img_f is None else\n"
     "                                                              self.get_slide(self.reference_img_f).name + \".png\"})", 1),
    ("registration.py", "                                                               img_params = img_specific_args,\n"
     "                                                               **self.non_rigid_reg_kwargs)",
     "                                                               img_params = img_specific_args,\n"
     "                                                               **{**self.non_rigid_reg_kwargs, REF_IMG_KEY:  # DIVA fix: unique name\n"
     "                                                                  None if self.reference_img_f is None else\n"
     "                                                                  self.get_slide(self.reference_img_f).name + \".png\"})", 1),
    ("serial_non_rigid.py", "        ref_img_idx = warp_tools.get_ref_img_idx(img_f_list, reference_name)\n",
     "        ref_img_idx = warp_tools.get_ref_img_idx(  # DIVA fix: by the unique names (files can share one)\n"
     "            [f if n is None else f\"{n}.png\" for n, f in zip(img_names, img_f_list)], reference_name)\n", 1),
    # pixel centres: a pixel's position is its centre, as image resizing has it: x' = (x + 0.5) * s - 0.5
    ("warp_tools.py", "\ndef get_warp_scaling_factors(",
     "\ndef _px_scale(xy, sxy):\n"
     "    \"\"\"Points to their place in an image scaled by `sxy` (x, y), pixels taken at their centres (as image\n"
     "    resizing has them): (xy + 0.5) * sxy - 0.5. DIVA fix: VALIS scaled corners (xy * sxy), which shifted every\n"
     "    point by half a pixel of the smaller image, differently per slide (most when one is turned).\"\"\"\n"
     "    return (xy + 0.5) * sxy - 0.5\n\n\n"
     "def get_warp_scaling_factors(", 1),
    ("warp_tools.py", "        in_src_xy = xy/src_sxy\n", "        in_src_xy = _px_scale(xy, 1/src_sxy)\n", 2),
    ("warp_tools.py", "                return rigid_xy*dst_sxy\n", "                return _px_scale(rigid_xy, dst_sxy)\n", 2),
    ("warp_tools.py", "        rigid_xy *= displacement_sxy\n", "        rigid_xy = _px_scale(rigid_xy, displacement_sxy)\n", 2),
    ("warp_tools.py", "        nonrigid_xy *= dst_sxy\n", "        nonrigid_xy = _px_scale(nonrigid_xy, dst_sxy)\n", 2),
    ("warp_tools.py", "        xy_in_reg_img = xy/dst_sxy\n", "        xy_in_reg_img = _px_scale(xy, 1/dst_sxy)\n", 1),
    ("warp_tools.py", "            xy_in_rigid /= displacement_sxy\n",
     "            xy_in_rigid = _px_scale(xy_in_rigid, 1/displacement_sxy)\n", 1),
    ("warp_tools.py", "        xy_inv *= src_sxy\n", "        xy_inv = _px_scale(xy_inv, src_sxy)\n", 1),
    ("registration.py", "            kp1_xy_in_uncropped_scaled = s*(kp1_xy + slide_obj.processed_crop_bbox[0:2])\n",
     "            kp1_xy_in_uncropped_scaled = warp_tools._px_scale(kp1_xy + slide_obj.processed_crop_bbox[0:2], s)  # DIVA fix\n"
     "            kp1_xy_fit = warp_tools.warp_xy(kp1_xy_in_uncropped_scaled, uncropped_reflect_M) if any_reflections else kp1_xy_in_uncropped_scaled  # DIVA fix: flipped in the whole image\n", 1),
    # mirrored slides: keypoints were flipped inside the tissue crop, then moved into the whole image and the transform
    # flipped about the whole image: off by the crop's distance from centre (unless centred). And check_M was given the
    # flipped points, so it compared the wrong points. Flipped once, in the whole image; check_M and matches unflipped.
    ("registration.py", "                kp1_xy = warp_tools.warp_xy(match_info.matched_kp1_xy, img_obj.reflection_M)\n",
     "                kp1_xy = match_info.matched_kp1_xy  # DIVA fix: flipped later, in the whole image\n", 1),
    ("registration.py", "            M_tform.estimate(kp2_xy_in_uncropped_warped, kp1_xy_in_uncropped_scaled)\n",
     "            M_tform.estimate(kp2_xy_in_uncropped_warped, kp1_xy_fit)  # DIVA fix\n", 1),
    ("registration.py", "            kp2_xy_in_uncropped_scaled = prev_s*(match_info.matched_kp2_xy + prev_slide_obj.processed_crop_bbox[0:2])\n",
     "            kp2_xy_in_uncropped_scaled = warp_tools._px_scale(match_info.matched_kp2_xy + prev_slide_obj.processed_crop_bbox[0:2], prev_s)  # DIVA fix\n", 1),
    # the size of the image warped for non-rigid came back as (width, height) where (rows, cols) is used: each slide
    # was read squeezed across and stretched down (the .svs: 2048 x 1466 for a 1466 x 2048 view)
    ("warp_tools.py", "    src_shape_rc = np.round(src_slide_bbox[2:] + src_slide_bbox[:2]).astype(int)\n",
     "    src_shape_rc = np.round(src_slide_bbox[2:] + src_slide_bbox[:2]).astype(int)[::-1]  # DIVA fix: (rows, cols)\n", 1),
    # the non-rigid box was cut from the images rounded up (warp_img), from the mask truncated (crop_img) and its field
    # put back truncated (embed): one pixel apart. Whole pixels from the start.
    ("registration.py", "            mask_bbox_xywh[2:] = np.round(mask_bbox_xywh[2:]).astype(int)\n",
     "            mask_bbox_xywh[2:] = np.round(mask_bbox_xywh[2:]).astype(int)\n"
     "            mask_bbox_xywh[0:2] = np.floor(mask_bbox_xywh[0:2]).astype(int)  # DIVA fix: whole pixels\n", 1),
    # tissue masks: the "not very colourful" filter scored each region by its single most colourful pixel and always
    # cut the scores in two (multi-Otsu), dropping real tissue whenever all regions were tissue (CMU-1: 2 of 4 pieces,
    # a different 2 on a re-saved copy). Typical colour per region; dropped only when well under the most colourful.
    ("preprocessing.py", "            colorfulness_img[r.slice][r_filled_img] = np.max(c[r.slice][r_filled_img])\n",
     "            colorfulness_img[r.slice][r_filled_img] = np.median(c[r.slice][r_filled_img])  # DIVA fix: typical\n", 1),
    ("preprocessing.py",
     "        n_colors_to_thresh = len(np.unique(colors_to_thresh))\n"
     "        if n_colors_to_thresh > 2:\n"
     "            color_thresh, _ = filters.threshold_multiotsu(colors_to_thresh)\n\n"
     "        else:\n"
     "            color_thresh = 0\n",
     "        # DIVA fix: drop a region only when well under the most colourful one (a forced split dropped tissue)\n"
     "        color_thresh = 0.5*colors_to_thresh.max() if colors_to_thresh.size else 0\n", 1),
    # images resized with pixel centres too (vips affine without output offsets maps corners; vips resize, centres)
    ("warp_tools.py", "    resized = img.affine(S,\n                         oarea=[0, 0, out_w, out_h],\n"
     "                         interpolate=interpolator,\n",
     "    resized = img.affine(S,\n                         oarea=[0, 0, out_w, out_h],\n"
     "                         odx=0.5*sx - 0.5, ody=0.5*sy - 0.5,  # DIVA fix: pixel centres\n"
     "                         interpolate=interpolator,\n", 1),
    ("warp_tools.py", "        warp_dxdy = vips_dxdy.affine(S,\n",
     "        warp_dxdy = vips_dxdy.affine(S, odx=0.5*S[0] - 0.5, ody=0.5*S[3] - 0.5,  # DIVA fix: pixel centres\n", 2),
    # a pyramid level as a picture of the whole level-0 frame (its true downsample, not stretched onto the frame)
    ("warp_tools.py", "\ndef resize_img(img, out_shape_rc, interp_method=\"bicubic\"):",
     "\ndef level_to_shape(img, reader, level, out_shape_rc):\n"
     "    \"\"\"DIVA fix: pyramid level `level` of `reader` scaled to `out_shape_rc` as a picture of the whole level-0\n"
     "    frame, by the level's downsample as the reader defines it (`reader.level_downsample_xy(level)`: OpenSlide's\n"
     "    own downsamples, whose level pixels start at the frame's corner and may run past its far edge), else level-0\n"
     "    size / level size (a level stretched to fit, as libvips builds pyramids). VALIS resized every level onto the\n"
     "    frame, right only for the second kind; level pixel j's centre is at (j + 0.5) * downsample - 0.5 either way.\"\"\"\n"
     "    if not isinstance(img, pyvips.Image):\n"
     "        img = numpy2vips(img)\n"
     "    dims = np.asarray(reader.metadata.slide_dimensions, dtype=float)\n"
     "    level0_wh = dims[0]\n"
     "    if hasattr(reader, \"level_downsample_xy\"):\n"
     "        ds = np.asarray(reader.level_downsample_xy(level), dtype=float)\n"
     "    else:\n"
     "        ds = level0_wh/dims[level]\n"
     "    out_h, out_w = [int(v) for v in out_shape_rc]\n"
     "    sx, sy = out_w*ds[0]/level0_wh[0], out_h*ds[1]/level0_wh[1]\n"
     "    scaled = img if (sx == 1 and sy == 1) else img.resize(sx, vscale=sy)  # pixel centres\n"
     "    if scaled.width < out_w or scaled.height < out_h:\n"
     "        scaled = scaled.embed(0, 0, max(out_w, scaled.width), max(out_h, scaled.height), extend=\"copy\")\n"
     "    return scaled.crop(0, 0, out_w, out_h)\n\n\n"
     "def resize_img(img, out_shape_rc, interp_method=\"bicubic\"):", 1),
    ("registration.py",
     "            vips_img = reader.slide2vips(level=level)\n\n"
     "            scaling = np.min(self.max_image_dim_px/np.array([vips_img.width, vips_img.height]))\n"
     "            if scaling < 1:\n"
     "                vips_img = warp_tools.rescale_img(vips_img, scaling)\n",
     "            vips_img = reader.slide2vips(level=level)\n\n"
     "            scaling = np.min(self.max_image_dim_px/np.array([vips_img.width, vips_img.height]))\n"
     "            if scaling < 1 or level > 0:  # DIVA fix: the level as a picture of the whole frame\n"
     "                _fs = min(np.min(self.max_image_dim_px/slide_dims[0]), slide_dims[level][0]/slide_dims[0][0])\n"
     "                vips_img = warp_tools.level_to_shape(vips_img, reader, level,\n"
     "                                                     np.round(slide_dims[0][::-1]*_fs).astype(int))\n", 1),
    ("registration.py",
     "        crop_resize_s = np.min(crop_max_dim/slide_obj.slide_dimensions_wh[crop_level])\n"
     "        img_to_crop = warp_tools.rescale_img(slide_obj.slide2vips(level=crop_level), scaling=crop_resize_s)\n",
     "        crop_f = crop_max_dim/np.max(slide_obj.slide_dimensions_wh[0])  # DIVA fix: the level as the whole frame\n"
     "        img_to_crop = warp_tools.level_to_shape(slide_obj.slide2vips(level=crop_level), slide_obj.reader, crop_level,\n"
     "            np.round(slide_obj.slide_dimensions_wh[0][::-1]*crop_f).astype(int))\n", 1),
    ("registration.py",
     "        vips_img = warp_tools.resize_img(vips_img, slide_obj.uncropped_processed_img_shape_rc)\n",
     "        vips_img = warp_tools.level_to_shape(vips_img, slide_obj.reader, level,  # DIVA fix\n"
     "                                             slide_obj.uncropped_processed_img_shape_rc)\n", 1),
    ("registration.py",
     "            img_to_warp = warp_tools.resize_img(vips_level_img, src_img_shape_rc)\n",
     "            img_to_warp = warp_tools.level_to_shape(vips_level_img, slide_obj.reader, closest_img_level,  # DIVA fix\n"
     "                                                    src_img_shape_rc)\n", 1),
    ("slide_tools.py",
     "    vips_slide = reader.slide2vips(level=level, series=series)\n    if M is None and dxdy is None:\n",
     "    vips_slide = reader.slide2vips(level=level, series=series)\n"
     "    if level > 0:  # DIVA fix: the level as a picture of the whole level-0 frame\n"
     "        vips_slide = warp_tools.level_to_shape(vips_slide, reader, level, reader.metadata.slide_dimensions[level][::-1])\n"
     "    if M is None and dxdy is None:\n", 1),
    ("feature_detectors.py", r"re:cv2\.(BRISK|KAZE|AKAZE)_create\(", r"cv2.xfeatures2d.\1_create(", 4),
    ("warp_tools.py", "    xy = np.array(xy, copy=False, ndmin=2)", "    xy = np.atleast_2d(np.asarray(xy))", 1),
    ("serial_rigid.py", "from fastcluster import linkage\n", "from scipy.cluster.hierarchy import linkage\n", 1),
    ("serial_rigid.py", "    Z = linkage(sq_D, 'single', preserve_input=True)", "    Z = linkage(sq_D, 'single')", 1),
    ("slide_io.py", '    is_ome = re.search(".ome", src_f) is not None and re.search(".tif*", src_f) is not None\n',
     '    name = os.path.basename(str(src_f)).lower()          # DIVA fix: the file name, not its folders\n'
     '    is_ome = re.search(r"\\.ome\\.tiff?$", name) is not None\n', 1),
    # ---- SuperPoint / SuperGlue
    ("feature_detectors.py", "from .superglue_models import superpoint\n", "", 1),
    ("feature_matcher.py", "from .superglue_models import matching, superglue, superpoint\n", "", 1),
    ("feature_matcher.py", r're:SUPERGLUE_FILTER_NAME = "superglue"\n"""[^"]*"""\n+', "", 1),
    ("micro_rigid_registrar.py", "Default is SuperPointFD.", "Default is DiskFD.", 2),
    # ---- Java / Bio-Formats, .czi
    ("slide_io.py", "import ome_types\nimport jpype\nfrom aicspylibczi import CziFile\nfrom tqdm import tqdm\nimport scyjava\n",
     "import ome_types\nimport openslide\nimport tifffile\nimport zarr\nfrom tqdm import tqdm\n", 1),
    ("slide_io.py", 'OPENSLIDE_RDR = "openslide"\n"""str: Name of OpenSlide reader"""\n',
     'OPENSLIDE_RDR = "openslide"\n"""str: Name of OpenSlide reader"""\n\n'
     'TIFFFILE_RDR = "tifffile"\n"""str: Name of tifffile reader"""\n', 1),
    ("slide_io.py", r're:BF_RDR = "bioformats"\n"""[^"]*"""\n+', "", 1),
    ("slide_io.py", r're:BF_FORMAT_F = os\.path\.join.*?(?=\ndef init_jvm\()',
     'ALL_READABLE_FORMATS = list(set(VIPS_READABLE_FORMATS))\n"""list: File extensions VALIS can read"""\n\n'
     'OME_TYPES_PARSER = "lxml"\n\n', 1),
    ("slide_io.py", r"re:        # Sometimes the image description found by `ome_types\.from_tiff`.*?(?=\n    return ome_obj\n)",
     '        if is_file:\n'
     '            valtils.print_warning(f"Could not get OME-XML for image {x}, due to the following error: {e}")\n', 1),
    ("slide_io.py", "def check_flattened_pyramid_tiff(src_f, check_with_bf=False):",
     "def check_flattened_pyramid_tiff(src_f):", 1),
    ("slide_io.py", r"re:\n    can_use_bf : bool\n\s*Whether or not Bioformats will read the slide in the same way\n", "\n", 1),
    ("slide_io.py", r"re: It seems that bioformats\n\s*does not recognize these as pyramid images\.", "", 2),
    ("slide_io.py", "    is_flattended_pyramid = False\n    can_use_bf = False\n", "    is_flattended_pyramid = False\n", 1),
    ("slide_io.py", "return is_flattended_pyramid, can_use_bf, None, None, None",
     "return is_flattended_pyramid, None, None, None", 1),
    ("slide_io.py", r"re:    # Now check if Bioformats reads it similarly #.*?levels_start_idx, n_channels\n",
     "    return is_flattended_pyramid, slide_dimensions, levels_start_idx, n_channels\n", 1),
    ("slide_io.py", r"re:is_flattended_pyramid, bf_reads_flat, slide_dimensions,\\\s*\n\s*levels_start_idx, n_channels = \\",
     "is_flattended_pyramid, slide_dimensions, levels_start_idx, n_channels = \\", 1),
    ("slide_io.py", "assert is_flattended_pyramid and not bf_reads_flat, ", "assert is_flattended_pyramid, ", 1),
    ("slide_io.py", "# BF Datatype may not match min/max values in the image",
     "# The datatype in the metadata may not match min/max values in the image", 1),
    ("slide_io.py", 'f"Bio-formats datatype is {self.metadata.bf_datatype}, "',
     'f"Metadata datatype is {self.metadata.bf_datatype}, "', 1),
    ("slide_io.py", "Get Bio-Formats datatype from values in metadata.", "Get the OME datatype from values in metadata.", 1),
    ("slide_io.py", "For example, BF metadata may have", "For example, the metadata may have", 1),
    ("slide_io.py", r"re:bf_px_num_type = FormatTools\.pixelTypeFromString\(self\.metadata\.bf_datatype\)\s*\n"
     r"\s*temp_np_type, max_v_for_type = bf_to_numpy_dtype\(bf_px_num_type, self\.metadata\.is_little_endian\)\s*\n"
     r"\s*if temp_np_type\.endswith\('4'\):\s*\n\s*np_type = \"float32\"\s*\n"
     r"\s*elif temp_np_type\.endswith\('8'\):\s*\n\s*np_type = \"float64\"",
     "n_bytes = np.dtype(slide_tools.BF_FORMAT_NUMPY_DTYPE[self.metadata.bf_datatype]).itemsize\n"
     "                np_type = \"float64\" if n_bytes == 8 else \"float32\"", 1),
    ("slide_io.py", r're:        if "image-description" in vips_img\.get_fields\(\):\n\s*is_image_J = .*?return slide_meta\n\n',
     "", 1),
    ("slide_io.py", r"re:        f_extension = slide_tools\.get_slide_extension\(self\.src_f\)\n"
     r"        if f_extension in BF_READABLE_FORMATS:.*?bf_reader\.metadata\.bf_datatype\n", "", 1),
    ("slide_io.py", "    If a slide can be read by openslide and bioformats, VipsSlideReader will be used\n"
     "    because it can be opened as a pyvips.Image.",
     "    Slides in a scanner format OpenSlide reads: OpenSlideReader (openslide-python). Other formats libvips reads:\n"
     "    VipsSlideReader, except OME-TIFFs holding several images: OmeTiffReader (tifffile). Flattened pyramid\n"
     "    TIFFs: FlattenedPyramidReader. Anything else: ImageReader (scikit-image).", 1),
    ("slide_io.py", r"re:    is_ome_tiff = check_is_ome\(src_f\)\n    is_tiff = .*?(?=    # Try using scikit-image)",
     GET_SLIDE_READER_BODY, 1),
    ("slide_io.py", "    f_extension = slide_tools.get_slide_extension(src_f)\n    if f_extension is None:\n        msg = f\"Unable to find reader",
     "    if os.path.isdir(src_f):           # DIVA: a DICOM slide is a folder, opened through DIVA's readers\n        return OpenSlideReader\n    f_extension = slide_tools.get_slide_extension(src_f)\n    if f_extension is None:\n        msg = f\"Unable to find reader", 1),
    ("slide_io.py", "\ndef get_slide_reader(src_f, series=None):", OPENSLIDE_READER.rstrip("\n") + "\n\n\ndef get_slide_reader(src_f, series=None):", 1),
    ("slide_tools.py", r"re:CZI_FORMAT_NUMPY_DTYPE = \{.*?\}\n\nCZI_FORMAT_TO_BF_FORMAT = .*?\n\n", "", 1),
    ("slide_tools.py", "# See slide_io.bf_to_numpy_dtype\n", "# OME pixel type codes\n", 1),
    ("slide_tools.py", "    is_czi = f_extension == \".czi\"\n", "", 1),
    ("slide_tools.py", "if can_use_openslide or is_ome_tiff or is_czi:", "if can_use_openslide or is_ome_tiff:", 1),
    ("slide_tools.py", r"re:\n    # Finally, see if Bioformats can read slide\..*?return TYPE_SLIDE_NAME\n", "\n", 1),
    ("registration.py", "from colorama import Fore\nimport jpype\n", "from colorama import Fore\n", 1),
    ("registration.py", "    try:\n        registrar = pickle.load(open(src_f, 'rb'))\n    except jpype._core.JVMNotRunning:\n"
     "        init_jvm()\n        registrar = pickle.load(open(src_f, 'rb'))\n",
     "    with open(src_f, 'rb') as f:\n        registrar = pickle.load(f)\n", 1),
    ("registration.py", r"re:\n\s*if slide_io\.ome is not None:\n\s*# Only kill JVM if it has been initialized\n\s*kill_jvm\(\)", "", 1),
    ("registration.py", "using pyvips,\n    bioformats, or openslide,", "using pyvips\n    or openslide,", 1),
    ("registration.py", "# Assuming images not read by bio-formats are RGB read using from openslide or png, jpeg, etc...",
     "# No pixel type in the metadata: assume RGB (openslide, png, jpeg, etc...)", 1),
    ("*", "Xml string created by bio-formats", "OME-XML of the slide", None),
    ("*", "String format of Bioformats datatype", "OME pixel type", None),
    ("*", "String indicating bioformats image datatype", "OME pixel type", None),
    ("*", "Get bioformats equivalent of the pyvips pixel type", "Get the OME pixel type of the pyvips pixel type", None),
    # scikit-image 0.26: SimilarityTransform takes one scale, not (x, y) (raised in the overlap crop, the default)
    ("registration.py", "        to_slide_transformer = transform.SimilarityTransform(scale=sxy)\n",
     "        to_slide_transformer = transform.AffineTransform(scale=sxy)  # DIVA fix: (x, y) scale\n", 1),
    ("warp_tools.py", "        S = transform.SimilarityTransform(scale=(sx, sy))\n",
     "        S = transform.AffineTransform(scale=(sx, sy))  # DIVA fix: (x, y) scale\n", 1),
    ("warp_tools.py", "        in_S = transform.SimilarityTransform(scale=(in_scale_x, in_scale_y))\n",
     "        in_S = transform.AffineTransform(scale=(in_scale_x, in_scale_y))  # DIVA fix: (x, y) scale\n", 1),
    # a slide's name (no extension) warned "Do not recognize format" on every lookup
    ("valtils.py", "    img_extension = slide_tools.get_slide_extension(fonly)\n",
     "    img_extension = slide_tools.get_slide_extension(fonly) if \".\" in fonly else None  # DIVA: names don't warn\n", 1),
]

DELETE_DEFS = {
    "slide_io.py": ["init_jvm", "kill_jvm", "get_bioformats_version", "get_bf_readable_formats", "bf_to_numpy_dtype",
                    "check_czi_jpegxr", "check_to_use_bioformats", "get_bioformats_reader_and_meta",
                    "BioFormatsSlideReader", "CziJpgxrReader", "VipsSlideReader._get_metadata_bf",
                    "VipsSlideReader._get_slide_dimensions_ometiff_bf"],
    "registration.py": ["init_jvm", "kill_jvm"],
    "feature_detectors.py": ["SuperPointFD"],
    "feature_matcher.py": ["SuperGlueMatcher"],
}
DELETE_PATHS = ["superglue_models", "data"]          # data/ only held the Bio-Formats format list

RENAMES = [("NUMPY_FORMAT_BF_DTYPE", "NUMPY_FORMAT_OME_DTYPE"), ("BF_FORMAT_NUMPY_DTYPE", "OME_FORMAT_NUMPY_DTYPE"),
           ("BF_DTYPE_PIXEL_TYPE", "OME_DTYPE_PIXEL_TYPE"), ("vips2bf_dtype", "vips2ome_dtype"),
           ("bf2vips_dtype", "ome2vips_dtype"), ("bf_datatype", "ome_datatype"), ("bf_pixel_type", "ome_pixel_type"),
           ("vips_bf_dtype", "vips_ome_dtype"), ("current_bf_dtype", "current_ome_dtype"), ("bf_type", "ome_type"),
           ("bf_dtype", "ome_dtype")]


def edit(root, problems):
    files = {p.name: p for p in root.glob("*.py")}
    for name, old, new, count in EDITS:
        for fname in (files if name == "*" else [name]):
            p = files[fname]
            s = p.read_text(encoding="utf-8")
            if old.startswith("re:"):
                pat = re.compile(old[3:], re.DOTALL)
                n = len(pat.findall(s))
                s2 = pat.sub(new if re.search(r"\\\d", new) else (lambda m: new), s)   # (literal unless \1)
            else:
                n = s.count(old)
                s2 = s.replace(old, new)
            if count is not None and n != count:
                problems.append(f"{fname}: expected {count}, found {n}: {old[:70]!r}")
                continue
            p.write_text(s2, encoding="utf-8")


def delete_defs(root, problems):
    for fname, names in DELETE_DEFS.items():
        p = root / fname
        for qual in names:
            s = p.read_text(encoding="utf-8")
            tree = ast.parse(s)
            parent, name = (qual.split(".") + [None])[:2] if "." in qual else (None, qual)
            scope = tree.body
            if parent:
                cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == parent), None)
                scope = cls.body if cls else []
            node = next((n for n in scope if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name), None)
            if node is None:
                problems.append(f"{fname}: {qual} not found")
                continue
            lines = s.splitlines(keepends=True)
            start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
            end = node.end_lineno
            while end < len(lines) and not lines[end].strip():
                end += 1
            p.write_text("".join(lines[:start] + lines[end:]), encoding="utf-8")


def rename(root):
    for p in root.glob("*.py"):
        s = p.read_text(encoding="utf-8")
        for a, b in RENAMES:
            s = re.sub(rf"\b{a}\b", b, s)
        p.write_text(s, encoding="utf-8")


def main():
    root = Path(importlib.util.find_spec("valis").origin).parent
    print(f"VALIS at {root}")
    if not (root.parent / "valis_wsi-1.2.0.dist-info").exists():
        sys.exit("not VALIS 1.2.0: these edits are written for it")
    if not (root / "superglue_models").exists() and "class OpenSlideReader" in (root / "slide_io.py").read_text("utf-8"):
        print("already done (reinstall VALIS first to run it again)")
        return
    problems = []
    edit(root, problems)
    delete_defs(root, problems)
    rename(root)
    for d in DELETE_PATHS:
        if (root / d).exists():
            shutil.rmtree(root / d)
    for p in root.rglob("__pycache__"):
        shutil.rmtree(p, ignore_errors=True)
    for p in root.glob("*.py"):                      # every file still compiles
        try:
            compile(p.read_text(encoding="utf-8"), str(p), "exec")
        except SyntaxError as e:
            problems.append(f"{p.name}: does not compile: {e}")
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if FORBIDDEN.search(line):
                problems.append(f"{p.name}:{i}: left over: {line.strip()[:90]}")
    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("done: fixed, restricted parts deleted, OpenSlide and OME-TIFF readers added; nothing left over")


if __name__ == "__main__":
    main()
