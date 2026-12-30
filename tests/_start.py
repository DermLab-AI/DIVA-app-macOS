"""Shared start for the older suites: DIVA now starts with no slide open (it used to open three demo
slides), so these open three real sample slides first, the last one active."""


def open_samples(win, names=("CMU-1-Small-Region.svs", "CMU-3.svs", "CMU-1.svs")):
    from PySide6.QtTest import QTest
    from workbench import slides as wsi
    from workbench.viewer import DATABASE, folder_slides
    by_name = {s.name: s for n in DATABASE for s in folder_slides(n)}
    opened = []
    for name in names:
        if name in by_name:
            win.open_slide(by_name[name])
            opened.append(by_name[name])
    QTest.qWait(300)
    wsi.TILES.wait()
    QTest.qWait(100)
    return opened


def open_model(win):
    """A model open in the Train tab: the Live Preview needs one (without one its switches are grayed out)."""
    tab = win.tools.ai
    tab.new_model("quick")
    tab._finish_rename()
    return tab.model


def ome_sample(number):
    """Prefer the original OME files. The local conversions retain their source names."""
    from workbench.slides import SAMPLE_DIR
    original = f"Leica-{number}.ome.tiff"
    alternative = {1: "Leica-1.scn.ome.tiff", 2: "Hamamatsu-2.ndpi.ome.tiff"}[number]
    folder = SAMPLE_DIR / "ome-tiff"
    if not (folder / original).exists() and (folder / alternative).exists():
        print(f"OME fixture {number} uses {alternative} (converted locally)", flush=True)
        return alternative
    return original
