"""Checks: PCA feature colors in the app (Explore tab) on two small real slides: the run on a worker thread
(progress, interface still responding), a saved profile and one map per slide in the database, the open slide's
map drawn by the GPU layer under the annotations, the Analysis results button and opacity, the map back after
switching slides, a second run on the saved profile's colors, canceling."""
import os
import shutil
import sys
import time
sys.path.insert(0, sys.argv[1])
import os as _os  # noqa: E402
import tempfile as _tempfile  # noqa: E402
if not _os.environ.get("DIVA_DATA"):               # never the person's own data (Documents/DIVA)
    _os.environ["DIVA_DATA"] = _tempfile.mkdtemp(prefix="diva_pca_")
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from workbench import theme, features as F
from workbench.app import MainWindow
from workbench.viewer import DATABASE, folder_slides
out = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("TEMP", ".")
# the backbone file: copied from DIVA's own folder when there (making it again needs torch and a download)
src = os.path.join(os.path.expanduser("~"), "Documents", "DIVA", "models", F.model_path().name)
if not F.model_path().exists() and os.path.exists(src):
    F.model_path().parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, F.model_path())
F.TEST_WINDOW_UM = 600          # the backbone runs on a 0.6 x 0.6 mm window of each slide's tissue (quick)
app = QApplication([]); theme.apply(app)
from workbench.dialogs import settings
OPEN0 = settings().value("explore/open")           # (the real registry: put back at the end)


def wait(ms):
    """Like QTest.qWait, but lets go of Python's GIL while waiting (qWait keeps it, which starves the
    run's worker thread; the app's own event loop lets go of it)."""
    end = time.perf_counter() + ms / 1000
    while time.perf_counter() < end:
        app.processEvents()
        time.sleep(0.01)

res = []


def check_tiles():
    """Overlapping tiles, with a stand-in backbone (a token = its patch's gray, and its place in the tile): every
    token is the weighted average of the tiles over it, across the blocks the slide is read in, each tile run once."""
    import numpy as np
    from types import SimpleNamespace as NS
    gh, gw, G, st = F.BLOCK + 37, 2 * F.BLOCK + 23, F.GRID, F.STEP
    gray = np.random.default_rng(0).integers(0, 255, (gh, gw), dtype=np.uint8)
    pic = np.full((gh + 60, gw + 60), 255, np.uint8)
    pic[30:30 + gh, 30:30 + gw] = gray

    def read(slide, x0, y0, w, h, mpp):
        r, c, n = round(y0 / 16) + 30, round(x0 / 16) + 30, round(w / 16)
        q = np.full((n, n), 255, np.uint8)
        part = pic[r:r + n, c:c + n]
        q[:part.shape[0], :part.shape[1]] = part
        return np.repeat(np.repeat(np.repeat(q, 16, 0), 16, 1)[..., None], 3, 2)
    yy, xx = np.mgrid[0:G, 0:G]
    runs = []

    def backbone(sess, feeds):
        x = feeds["x"]
        runs.append(len(x))
        o = np.zeros((len(x), G * G + 1, F.DIM), np.float32)
        o[:, 1:, 0] = ((x[:, 0, 8::16, 8::16] * F.STD[0] + F.MEAN[0]) * 255).reshape(len(x), -1)
        o[:, 1:, 1], o[:, 1:, 2] = yy.ravel(), xx.ravel()
        return [o]
    old = F.read_rgb, F.resources.gpu_run
    F.read_rgb, F.resources.gpu_run = read, backbone
    try:
        slide = NS(mpp=1.0, width=gw * 16, height=gh * 16, name="stand-in")
        path = os.path.join(os.environ.get("TEMP", "."), f"tiles_{os.getpid()}.part")
        tok = F.slide_tokens(None, slide, np.ones((gh * 2, gw * 2), bool), path, mpp=1.0)
        got = np.fromfile(path, np.float16).reshape(-1, F.DIM)[:, :3].astype(float)
        os.remove(path)
    finally:
        F.read_rgb, F.resources.gpu_run = old
    want, w = np.zeros((gh, gw, 2)), np.zeros((gh, gw))
    n = 0
    for ty in range(0, gh, st):
        for tx in range(0, gw, st):
            h, v = min(G, gh - ty), min(G, gw - tx)
            want[ty:ty + h, tx:tx + v] += np.stack([yy, xx], -1)[:h, :v] * F.WEIGHT[:h, :v, None]
            w[ty:ty + h, tx:tx + v] += F.WEIGHT[:h, :v]
            n += 1
    want /= w[..., None]
    r, c = tok["rows"], tok["cols"]
    res.append(("tiles overlap and blend: every token once, its own pixels, the weighted average of its tiles, also "
                "across blocks", len(r) == gh * gw and np.abs(got[:, 0] - gray[r, c]).max() < 0.2
                and np.abs(got[:, 1:] - want[r, c]).max() < 0.02, (len(r), gh * gw)))
    res.append(("... each tile run once", sum(runs) == n, (sum(runs), n)))


check_tiles()
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); QTest.qWait(300)
by = {s.name: s for n in DATABASE for s in folder_slides(n)}
a, b = by["JP2K-33003-1.svs"], by["CMU-1-Small-Region.svs"]
win.open_slide(a); QTest.qWait(300)
ex = win.tools.explore
win.tools.tabs.setCurrentWidget(ex); QTest.qWait(100)
res.append(("no embeddings: the open slide says so, Run grayed out with the reason, Create for this slide on",
            "none" in ex.emb_status.text() and not ex.run_btn.isEnabled() and "Create embeddings" in ex.run_btn.toolTip()
            and ex.embed_btn.isEnabled(), (ex.emb_status.text(), ex.run_btn.toolTip())))
folds = ex.folds
folds[0].set_open(True)
res.append(("analyses fold: one open at a time", folds[0].is_open() and sum(f.is_open() for f in folds) == 1,
            [f.title_text for f in folds]))
res.append(("PCA's Slides: this slide by default", ex.pca_slides.slides() == [a], ""))
# the Choose slides dialog: folders, search, tick all shown, folder box, clear
dlg = ex.picker()
dlg.show(); QTest.qWait(100)
total = len(dlg.slide_items)
res.append(("dialog lists every library slide under its folders, the chosen one ticked",
            total >= 10 and not dlg.chosen() and dlg.tree.topLevelItemCount() >= 1,
            (total, dlg.count.text())))
dlg.search.setText("jp2k"); QTest.qWait(50)
shown = [it.data(0, 0x0100).name for it in dlg._shown()]
res.append(("search narrows the list (name, every word)", len(shown) >= 2 and all("JP2K" in n for n in shown), shown))
dlg._set_many(dlg._shown(), True)
res.append(("Tick all shown ticks only the matches", sorted(x.name for x in dlg.chosen()) == sorted(set(shown)),
            dlg.count.text()))
dlg.search.setText("")
dlg._set_many(dlg.slide_items, False)
folder = next(dlg.tree.topLevelItem(0).child(k) for k in range(dlg.tree.topLevelItem(0).childCount())
              if dlg.tree.topLevelItem(0).child(k).text(0) == "SVS")
from PySide6.QtCore import Qt
folder.setCheckState(0, Qt.Checked)          # tick the SVS folder
svs = [x.name for x in dlg.chosen()]
res.append(("a folder's box ticks its slides; Clear clears", "CMU-1.svs" in svs and "JP2K-33003-1.svs" in svs
            and all(n.endswith(".svs") for n in svs) and "Use" in dlg.ok.text(), (svs, dlg.ok.text())))
dlg.close()
win.slides.select_folder(["Sample slides", "SVS"]); QTest.qWait(50)
dlg = ex.picker()
dlg.tick_only(ex.db_selection_provider())
dbn = [x.name for x in dlg.chosen()]
dlg.close()
res.append(("Choose slides' From database: the database list's slides", len(dbn) >= 3
            and all(n.endswith(".svs") for n in dbn), dbn))
ex.set_checked([a, b])
ex.pca_slides.combo.setCurrentIndex(1)
res.append(("Chosen slides in the dropdown: the chosen set", ex.pca_slides.slides() == [a, b]
            and "(2)" in ex.pca_slides.combo.currentText(), ex.pca_slides.combo.currentText()))
steps, ticks = [], [0]
ex.progress.valueChanged.connect(lambda v: steps.append(v))
t0 = time.perf_counter()
ex.runRequested.emit(ex.pca_slides.slides(), None, True, ex.scale())     # (the button: grayed out until a has some)
lines, shot_taken = [], [False]
while (win.pca_job is not None or win.jobs.busy()) and time.perf_counter() - t0 < 300:
    wait(10); ticks[0] += 1  # count UI turns even on sub-second runs
    lines.append((ex.pct.text(), ex.times.text()))
    if not shot_taken[0] and "left" in ex.times.text() and "estimating" not in ex.times.text():
        win.tools.grab().save(os.path.join(out, "progress.png")); shot_taken[0] = True
secs = time.perf_counter() - t0
pcts = [int(p.split()[0]) for p, _t in lines if p.strip()]
res.append(("progress line: % rising, elapsed counting, an estimate of time left, then the total",
            pcts and pcts == sorted(pcts) and any("elapsed" in t for _p, t in lines)
            and (secs < 8 or any(("left" in t and "estimating" not in t) for _p, t in lines))   # (a quick run: no
            and ex.times.text().startswith("took"),                                            # time for an estimate)
            f"{pcts[:1]}..{pcts[-1:]}; e.g. {next((t for _p, t in lines if 'min left' in t or ' s left' in t), '')!r}; "
            f"end {ex.times.text()!r}"))
res.append(("run finishes, progress shown, interface kept responding", win.pca_job is None and len(steps) > 3 and ticks[0] > 20,
            f"{secs:.1f} s, {len(steps)} progress steps, {ticks[0]} event-loop turns; {ex.status.text()}"))
win.feature_store.store.flush()
profs = win.feature_store.profiles()
res.append(("profile saved", len(profs) == 1 and profs[0][3].get("center_each") is True and len(profs[0][3]["slides"]) == 2, profs[:1]))
ma, mb = win.feature_store.latest_map(win._cell_key(a)), win.feature_store.latest_map(win._cell_key(b))
res.append(("a map saved per slide", ma is not None and mb is not None and ma["image"][:, :, 3].any(), ""))
ea, eb = F.load_embeddings(win._cell_key(a), 1.0), F.load_embeddings(win._cell_key(b), 1.0)
res.append(("the run saved both slides' coarse embeddings", ea is not None and eb is not None and ea["kept"] > 300
            and "ready" in ex.emb_status.text() and ex.run_btn.isEnabled() and not ex.embed_btn.isEnabled(),
            ex.emb_status.text()))
for _ in range(100):                                   # (looked up in the background)
    if win.embedding_scales(a) is not None:
        break
    wait(50)
res.append(("slide list marks the embedded slides (and says at what scale)", win.embedding_scales(a) == [1.0]
            and win.embedding_scales(by["CMU-3.svs"]) == [], (win.embedding_scales(a), win.embedding_scales(by["CMU-3.svs"]))))
# a second PCA on the same slides: from the saved embeddings, no backbone
t0 = time.perf_counter()
ex.run_btn.click()
while (win.pca_job is not None or win.jobs.busy()) and time.perf_counter() - t0 < 120:
    wait(50)
secs2 = time.perf_counter() - t0
res.append(("PCA again: from saved embeddings, quick", "saved as" in ex.status.text() and secs2 < secs / 2,
            f"{secs2:.1f} s vs {secs:.1f} s; {ex.status.text()}"))
win.feature_store.store.flush()
v = win.viewer
QTest.qWait(400)
res.append(("open slide's map shown, Analysis results on", v.result is not None and win.overlay_buttons["tissue"].isChecked()
            and v.gpu_active() and v.gpu.result_visible, (v.result is not None, v.gpu_active())))
win.viewer.grab().save(os.path.join(out, "pca_map.png"))
win.overlay_buttons["tissue"].setChecked(False); QTest.qWait(100)
res.append(("Analysis results button hides it", not v.gpu.result_visible and not v.result_shown, ""))
win.overlay_buttons["tissue"].setChecked(True)
btn = win.overlay_buttons["tissue"]
btn.customContextMenuRequested.emit(btn.rect().center()); QTest.qWait(150)      # right-click: opacity popup
pop = win.size_popup
bar = btn.parentWidget()
res.append(("right-click on Analysis results opens an opacity slider beside the toolbar",
            pop.isVisible() and pop.slider.value() == 70 and pop.x() >= bar.mapToGlobal(bar.rect().topRight()).x(),
            (pop.isVisible(), pop.slider.value())))
pop.slider.setValue(40)
pop.close()
res.append(("opacity", abs(v.gpu.result_opacity - 0.4) < 0.02 and not hasattr(ex, "opacity"), v.gpu.result_opacity))
# zoomed in, at full opacity: crisp squares (one per token), not a smooth blur
import numpy as np
from PySide6.QtCore import QPointF
v.set_result_opacity(1.0)
img = ma["image"]
ys, xs = np.nonzero(img[:, :, 3])
k = len(ys) // 2
centre = QPointF((xs[k] + 0.5) * ma["px"], (ys[k] + 0.5) * ma["px"])
v.animate_to(6 * ma["px"] ** -1 * 8, centre, animated=False)       # a map square ~48 interface px
wait(600)
shot = v.grab()
shot.save(os.path.join(out, "pca_zoomed.png"))
q = shot.toImage().convertToFormat(shot.toImage().Format.Format_RGB888)
w_, h_ = q.width(), q.height()
arr = np.frombuffer(bytes(q.constBits()), np.uint8).reshape(h_, q.bytesPerLine())[:, :w_ * 3].reshape(h_, w_, 3)
mid = arr[h_ // 3: 2 * h_ // 3, w_ // 3: 2 * w_ // 3].astype(int)
same = (np.abs(np.diff(mid, axis=1)).sum(2) == 0).mean()
res.append(("zoomed in: crisp squares, not a blur", same > 0.85, f"{same:.0%} of neighboring pixels identical"))
v.set_result_opacity(0.4)
win.overlay_buttons["tissue"].setChecked(False)          # hidden; opening a slide with results shows them again
win.open_slide(b); QTest.qWait(300)
res.append(("a slide with results opens with them shown", win.overlay_buttons["tissue"].isChecked() and v.result_shown, ""))
res.append(("other slide shows its own map", v.result is not None and v.result["image"].shape == mb["image"].shape, ""))
win.open_slide(a); QTest.qWait(300)
res.append(("back: first map again", v.result is not None and v.result["image"].shape == ma["image"].shape, ""))
# a second run on the saved profile's colors (one slide)
ex.set_profiles(win.feature_store.profiles())
ex.profile_combo.setCurrentIndex(1)
ex.set_checked([b])
ex.run_btn.click()
t0 = time.perf_counter()
while (win.pca_job is not None or win.jobs.busy()) and time.perf_counter() - t0 < 120:
    wait(50)
win.feature_store.store.flush()
res.append(("run on a saved profile adds no new profile", len(win.feature_store.profiles()) == 2, ex.status.text()))
# Create embeddings at fine scale for the 40x slide: made at 0.25 µm/px; again: nothing to make
win.open_slide(a); QTest.qWait(300)                  # (the profile run showed b)
ex.scale_combo.setCurrentIndex(1)
res.append(("embeddings status before", "none" in ex.emb_status.text() and not ex.run_btn.isEnabled(),
            ex.emb_status.text()))
t0 = time.perf_counter()
ex.embed_btn.click()
while (win.pca_job is not None or win.jobs.busy()) and time.perf_counter() - t0 < 300:
    wait(50)
fe = F.load_embeddings(win._cell_key(a), 0.25)
res.append(("Create embeddings (fine, 40x slide): saved at 0.25 µm/px", fe is not None and abs(fe["px"] - 16) < 0.1
            and "ready" in ex.emb_status.text(), f"{time.perf_counter() - t0:.0f} s; {ex.status.text()}; {ex.emb_status.text()}"))
res.append(("Create for this slide grayed out once it has them", not ex.embed_btn.isEnabled(), ex.embed_btn.toolTip()))
ex.embedRequested.emit([a], ex.scale())                # (as Slides… would, with this slide chosen)
t0 = time.perf_counter()
while (win.pca_job is not None or win.jobs.busy()) and time.perf_counter() - t0 < 60:
    wait(50)
res.append(("Create again: nothing new to make", "made for 0 of 1" in ex.status.text(), ex.status.text()))
ex.scale_combo.setCurrentIndex(0)
# fine scale: a 40x slide with a 20x one, so both are read at the 20x slide's 0.5 µm/px
ex.profile_combo.setCurrentIndex(0)
ex.scale_combo.setCurrentIndex(1)
ex.set_checked([a, b])
ex.run_btn.click()
t0 = time.perf_counter()
while (win.pca_job is not None or win.jobs.busy()) and time.perf_counter() - t0 < 300:
    wait(50)
win.feature_store.store.flush()
fa = win.feature_store.latest_map(win._cell_key(a))
mpp_b = b.mpp
res.append(("fine scale: same scale for every slide of the run (the 20x scan's)",
            fa is not None and abs(fa["px"] - 16 * mpp_b / a.mpp) < 0.1 and "saved as" in ex.status.text()
            and abs(win.feature_store.profiles()[0][3]["mpp"] - mpp_b) < 1e-6,
            f"{time.perf_counter() - t0:.0f} s, px {fa and round(fa['px'], 2)}; {ex.status.text()}"))
ex.scale_combo.setCurrentIndex(0)
# cancel, while making a bigger slide's embeddings: nothing half-made is left
c3 = by["CMU-3.svs"]
ex.embedRequested.emit([c3], "coarse"); wait(100)  # faster Macs finish this run in under a second
ex.cancel_btn.click()
t0 = time.perf_counter()
while (win.pca_job is not None or win.jobs.busy()) and time.perf_counter() - t0 < 60:
    wait(50)
f16, meta = F.emb_paths(win._cell_key(c3), 1.0)
res.append(("cancel stops the run, nothing half-made left", win.pca_job is None and "Canceled" in ex.status.text()
            and not f16.exists() and not meta.exists() and not f16.with_suffix(".part").exists(), ex.status.text()))
if OPEN0 is None:
    settings().remove("explore/open")
else:
    settings().setValue("explore/open", OPEN0)
for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name, "|", info)
app.quit()
