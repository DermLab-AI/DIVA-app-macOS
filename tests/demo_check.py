"""Exercise the four demo views against real jobs and saved results on the public CMU field."""
import os
from pathlib import Path
import sys
import tempfile
import time

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
os.environ["DIVA_DEMO"] = "1"
if "--prepare" in sys.argv:
    os.environ["DIVA_DATA"] = str(root / ".local" / "Demo")
else:
    os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_demo_")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from workbench import slides
from workbench.startup import make_app
from workbench.app import MainWindow
from workbench.demo import Demo, STEPS, SAMPLE


def wait_until(predicate, timeout=120):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert predicate(), (demo.hint.text(), [(j.state, j.message) for j in w.jobs.jobs])


def check(text, ok):
    assert ok, (text, demo.hint.text())
    print("PASS", text, flush=True)


app = make_app([])
w = MainWindow()
w.demo = demo = Demo(w)
w.showMaximized()
try:
    QTest.qWaitForWindowExposed(w)
    QTest.qWait(300)
    check("public sample opens", w.active and Path(w.active.path) == SAMPLE and not w.active.error)
    v = w.viewer
    for n, title in enumerate(STEPS):
        b = demo.steps.button(n)
        check(f"{title} control visible and enabled", b.isVisible() and b.isEnabled())
        QTest.mouseClick(b, Qt.LeftButton)
        wait_until(lambda: demo.job is None)
        QTest.qWait(200)
        slides.TILES.wait()
        QTest.qWait(100)
        print("  ", demo.hint.text(), flush=True)
        if n:
            run = w.shown_run(w.active)
            check(f"{title} shows a completed analysis", run and run["status"] == "done"
                  and run["kind"] == ("", "area", "nuclei", "pca")[n]
                  and v.result_shown and v.result and v.result["run"] == run["id"])
            if n == 1:
                check("tissue area is positive", run["summary"]["total"] > 0)
            if n == 2:
                check("real detections at native scale", len(v.result["points"][0]) > 0 and v.transform().m11() == 1)
        else:
            check("original slide without analysis", not v.result_shown)
        image = v.screenshot()
        check(f"{title} screenshot", image and image.save(str(out / f"demo-{n}.png")))
        w.grab().scaledToWidth(1200, Qt.SmoothTransformation).save(str(out / f"ui-{n}.png"))
    check("tissue and feature maps change the rendered pixels", all(
        (out / "demo-0.png").read_bytes() != (out / f"demo-{n}.png").read_bytes() for n in (1, 3)))
    jobs = len(w.jobs.jobs)
    for n in (2, 1, 3, 0):
        QTest.mouseClick(demo.steps.button(n), Qt.LeftButton)
        QTest.qWait(75)
    check("revisiting all views reuses results and restores original", not v.result_shown and len(w.jobs.jobs) == jobs)
    if "--prepare" not in sys.argv:
        # The library is editable. A folder rename must not break the tour on launch.
        tree = w.slides.tree
        folder = tree.currentItem()
        folder.setText(0, "Renamed sample folder")
        QTest.qWait(60)
        tree.setCurrentItem(tree.topLevelItem(0))
        demo.start()
        QTest.qWait(60)
        check("demo finds its sample even after the folder was renamed",
              tree.currentItem() is folder and folder.text(0) == "Renamed sample folder"
              and w.slides.selected_slides() == [demo.slide] and w.active is demo.slide)
    print(f"Jobs launched: {jobs}", flush=True)
finally:
    w.close()
    slides.shutdown()
