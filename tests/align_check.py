"""Aligning slides (registration with VALIS, in its own process): the slide list's right-click entries; what
can't be aligned; a small sample slide aligned to a copy of itself (the answer is known: no shift), with its steps,
report, accuracy, point mapping and saved result; Cancel; exporting the aligned images (DIVA's own writer) and
canceling that. About 4 minutes.
argv: project root."""
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_align_")))
import numpy as np  # noqa: E402
from PySide6.QtCore import QEventLoop, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import align, align_export as AE, align_host as AH, slides as wsi, theme, widgets as WG  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402
from leave import leave  # noqa: E402

res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


left_seen = []


def wait_job(limit=240):
    t0 = time.time()
    while win.align.job is not None and time.time() - t0 < limit:
        if win.align.progress is not None and "left" in win.align.progress.elapsed.text():
            left_seen.append(win.align.progress.elapsed.text())
        wait(200)
    return time.time() - t0


if align.valis_python() is None:
    print("SKIP aligning: the alignment packages (requirements-align.txt) aren't installed")
    sys.exit(0)

app = QApplication.instance() or QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1400, 900); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
by_name = {s.name: s for n in DATABASE for s in folder_slides(n)}
A = by_name["CMU-1-Small-Region.svs"]
tmp = Path(tempfile.mkdtemp(prefix="diva_align_files_"))
copy = tmp / "CMU-1-Small-Region-copy.svs"
shutil.copyfile(A.path, copy)
C = wsi.RealSlide(copy)

# the right-click menu
shown = []
orig = WG._menu


class _NoMenu:
    def exec(self, *a, **k):
        return None


WG._menu = lambda parent, entries, say: (shown.append({e[0]: (e[2] if len(e) > 2 else True) for e in entries if e}),
                                         _NoMenu())[1]
lst = win.slides.list
items = [lst.item(i) for i in range(lst.count())]
lst.clearSelection()
items[0].setSelected(True)
win.slides._slide_menu(lst.visualItemRect(items[0]).center())
one = shown[-1] if shown else {}
items[1].setSelected(True)
win.slides._slide_menu(lst.visualItemRect(items[0]).center())
two = shown[-1] if shown else {}
WG._menu = orig
check("right-click: one Analyze… and one Registrations…, for one slide or several",
      one.get("Analyze…") is True and two.get("Analyze 2 slides…") is True and one.get("Registrations…") is True
      and two.get("Registrations…") is True, (one, two))
check("... Open registered slides grayed out for a slide that isn't aligned; the rest is in the windows",
      one.get("Open registered slides") is False
      and not {"Find nuclei…", "Quantify…", "Align slides…", "Alignment report", "Export aligned images…"} & set(one), one)
from workbench import align_host as AH, pickers as PK  # noqa: E402
regs, done = [], []


def answer(dlg):
    regs.append(dlg)
    if act is not None:
        getattr(dlg, act).click()
    return dlg.action is not None


AH.RegistrationsDialog.exec = answer
start, win.align.start = win.align.start, lambda sl: done.append(list(sl))
act = "new_btn"
win.slides.registrations.emit([A, C])
check("Registrations… of slides not aligned yet: says so, New registration… aligns them",
      not regs[-1].found and regs[-1].empty.isVisibleTo(regs[-1]) and not regs[-1].tools.isVisibleTo(regs[-1])
      and done == [[A, C]], done)
other = next(s for s in by_name.values() if s is not A)
was_exec, PK.SlidePicker.exec = PK.SlidePicker.exec, lambda dlg: dlg.tick_only([A, other]) or True
win.slides.registrations.emit([A])
check("... with one slide, it first asks which others", len(done) == 2 and set(map(id, done[-1])) == {id(A), id(other)}, done)
PK.SlidePicker.exec = was_exec
win.align.start = start

# what can't be aligned
dicom = next((s for s in by_name.values() if getattr(s, "is_dicom", False)), None)
check("can't align: one slide", align.problem([A]) == "Select two slides or more", align.problem([A]))
check("... the same file twice", "twice" in (align.problem([A, wsi.RealSlide(A.path)]) or ""))
check("a DICOM folder can be aligned (VALIS reads it through DIVA's readers)",
      dicom is None or align.problem([A, dicom]) is None, align.problem([A, dicom]) if dicom else None)
empty = Path(tempfile.mkdtemp(prefix="diva_align_empty_"))
check("... but not a folder without DICOM files", "can't be aligned yet" in (align.problem([A, wsi.RealSlide(empty)]) or ""),
      align.problem([A, wsi.RealSlide(empty)]))
# aligned images' file names: never the same for two slides (CMU-1.svs and CMU-1.ndpi used to share one)
class _S:
    def __init__(self, name, lib_id=None):
        self.name, self.lib_id = name, lib_id


n1 = align.image_names([_S("CMU-1.svs", 3), _S("CMU-1.ndpi", 7), _S("CMU-1.mrxs", 9)])
n2 = align.image_names([_S("CMU-1.svs"), _S("CMU-1.ndpi"), _S("a.b.ome.tiff")])
n3 = align.image_names([_S("x.svs", 1), _S("x.svs", 1)])
check("aligned image names: the slide's name and ID; its format outside the library; never two the same",
      n1 == ["CMU-1_slide3_aligned.ome.tiff", "CMU-1_slide7_aligned.ome.tiff", "CMU-1_slide9_aligned.ome.tiff"]
      and n2 == ["CMU-1_svs_aligned.ome.tiff", "CMU-1_ndpi_aligned.ome.tiff", "a.b_ome-tiff_aligned.ome.tiff"]
      and len(set(n3)) == 2, (n1, n2, n3))

# the time estimate: rates from earlier alignments, else the defaults; exporting grows with the megapixels
dflt = align.estimate([], [100.0, 100.0])
hist = [{"n": 2, "mpx": [50.0, 50.0], "seconds": {"Fine alignment": 10.0}, "exports": [{"mpx": 100.0, "seconds": 30.0}]}]
mine = align.estimate(hist, [100.0, 100.0])
names_w = align.step_names()
ex = align.export_estimate(hist, [100.0, 50.0])
check("time estimate: the defaults with no history, this computer's own times after; exports from earlier exports",
      len(dflt) == 6 and abs(mine[names_w.index("Fine alignment")] - 10.0) < 1e-6 and abs(mine[0] - dflt[0]) < 1e-6
      and abs(ex[0] - 30.0) < 1e-6 and abs(ex[1] - 15.0) < 1e-6
      and abs(align.export_estimate([], [10.0])[0] - 10 * align.EXPORT_RATE) < 1e-9, (dflt, mine, ex))

dlg = AH.AlignDialog([A, C], win)
check("the dialog says about how long it takes, and has no image writing any more",
      dlg.time.text().startswith(("About", "Under")) and not hasattr(dlg, "write") and dlg.ok.isEnabled(),
      dlg.time.text())
dlg.close()
check("an alignment from before 0.3.0 (no warps kept) can't be exported", not AE.can_export({"g1_xs": 0})
      and not AE.can_export(None))

# align the slide to a copy of itself: the answer is no shift
class Dialog(AH.AlignDialog):
    def exec(self):
        return True


AH.AlignDialog = Dialog
steps_seen = []
win.align.start([A, C])
job = win.align.job
job.step.connect(lambda k, extra: steps_seen.append(k))
panel = win.align.progress
check("the progress panel shows while it runs, not blocking the window", panel is not None and panel.isVisible()
      and not panel.isModal())
secs = wait_job()
names = panel.names if panel is not None else []
check("... every step in turn (Reading slides … Checking accuracy, Saving)",
      names == ["Reading slides", "Finding tissue", "Matching features", "Fine alignment", "Checking accuracy",
                "Saving"] and sorted(set(steps_seen)) == list(range(len(names))), (names, steps_seen))
check("... with the time left while it runs", bool(left_seen), left_seen[-1:] if left_seen else None)
check("... then it closes and the report opens", win.align.job is None and win.align.report is not None
      and win.align.report.isVisible(), f"{secs:.0f} s")
store = win.align.store
a = store.for_slide(align.slide_key(A))
a = a[0] if a else None
pair = a["report"]["pairs"][0] if a else {}
check("the alignment is saved, done", a is not None and a["status"] == "done", a and a["status"])
check("... with the slides' sizes and how long each step took, for the next estimate",
      a is not None and a["report"].get("n") == 2 and all(m > 0 for m in a["report"].get("mpx", [0]))
      and set(a["report"]["seconds"]) >= set(align.STEPS), a and {k: a["report"].get(k) for k in ("n", "mpx")})
check("accuracy: under 0.5 µm on the copy (truth: no shift), 10 patches or more, no grade",
      "grade" not in pair and pair.get("median", 9) < 0.5 and pair.get("n", 0) >= 10, pair)
data = store.data(a["id"]) if a else None
pts = np.array([[300.0, 400.0], [1500.0, 2000.0], [2000.0, 600.0]])
if data is not None:
    there = align.map_points(data, 1, pts, to_reference=False)
    back = align.map_points(data, 1, there, to_reference=True)
    off = float(np.abs(there - pts).max())
    rt = float(np.abs(back - pts).max())
else:
    off = rt = None
check("points map to the same place on the copy (within 2 px) and back", off is not None and off < 2 and rt < 2,
      (off, rt))
check("VALIS's warp of each slide is kept (what exporting needs)", data is not None and AE.can_export(data)
      and "w1_M" in data and "w1_dxdy" in data, sorted(k for k in (data or {}) if k.startswith("w1_")))
check("the report shows the overlay picture", data is not None and data["overlay1"].ndim == 3
      and win.align.report.findChildren(type(win.align.report.title_label))
      and any(lb.pixmap() is not None and not lb.pixmap().isNull()
              for lb in win.align.report.findChildren(type(win.align.report.title_label))))
shot = AH.RegistrationsDialog([A], win.align.store.for_slide(align.slide_key(A)), True, win)
shot.show(); wait(200)
shot.grab().save(str(Path(sys.argv[2] if len(sys.argv) > 2 else ".") / "registrations.png"))
shot.close()
act, was_show, reports = "report_btn", win.align.show_report, []
win.align.show_report = reports.append
win.slides.registrations.emit([A])
win.align.show_report = was_show
check("Registrations… now lists it, with its reference and error, and opens its report", win.align.has_report(C)
      and regs[-1].list.topLevelItemCount() == 1 and regs[-1].list.topLevelItem(0).text(1) == A.name
      and "µm" in regs[-1].list.topLevelItem(0).text(2) and reports and reports[0]["id"] == a["id"],
      [regs[-1].list.topLevelItem(0).text(k) for k in range(4)] if regs[-1].found else None)
check("... and the report's Export aligned images… enabled", win.align.report.export_btn.isEnabled())
again = align.AlignStore(win._store).for_slide(align.slide_key(C))
check("... and it's still there read back from the database", again and again[0]["report"] == a["report"])
win.align.report.close()

# Cancel
win.align.start([A, C])
job = win.align.job
steps_seen.clear()
job.step.connect(lambda k, extra: steps_seen.append(k))
t0 = time.time()
while 2 not in steps_seen and time.time() - t0 < 90:          # canceled while VALIS works (matching features)
    wait(200)
pid = job.proc.pid
win.align.progress.cancel_btn.click()
wait_job(60)
b = store.get(max(store._all))
check("Cancel: stops, marked canceled, its temporary files gone", b["status"] == "cancelled" and not job.tmp.exists(),
      (b["status"], job.tmp.exists()))
check("... and VALIS's process has ended", job.proc.poll() is not None, pid)

# exporting the aligned images
out = tmp / "aligned"
out.mkdir()
which = [None]


class Export(AH.ExportDialog):
    def exec(self):
        self.folder = str(out)
        if which[0] is not None:
            for k, c in enumerate(self.checks):
                c.setChecked(k in which[0])
        return True


AH.ExportDialog = Export
a = store.for_slide(align.slide_key(A))[0]
names = [AE.image_file(a, 0), AE.image_file(a, 1)]
win.align.report.export_btn.click()
panel = win.align.progress
check("Export aligned images…: a progress panel, not blocking the window", panel is not None and panel.isVisible()
      and not panel.isModal() and panel.names == [A.name, C.name], panel and panel.names)
secs = wait_job()
files = sorted(p.name for p in out.iterdir())
check("... one OME-TIFF per slide (name and slide ID), nothing half-written left",
      files == sorted(names) and f"_slide{A.lib_id}_" in "".join(files), (files, f"{secs:.0f} s"))
ref = wsi.RealSlide(out / names[0]); ref.open()
cp = wsi.RealSlide(out / names[1]); cp.open()
A.open()
check("... DIVA opens them: OME-TIFF pyramids the reference's size and pixel size",
      ref.error is None and cp.error is None and ref.format == "OME-TIFF" and (ref.width, ref.height) == (A.width,
      A.height) and (cp.width, cp.height) == (A.width, A.height) and ref.level_count > 1
      and abs((ref.mpp or 0) - A.mpp) < 1e-3, (ref.error, cp.error, ref.width, ref.height, ref.level_count, ref.mpp))
from workbench import features  # noqa: E402
x0, y0, s_ = 512, 1024, 1024
import imagecodecs  # noqa: E402
src = features.read_rgb(A, x0, y0, s_, s_, A.mpp)                     # (x0, y0: on the 512 px tile grid)
src = np.vstack([np.hstack([imagecodecs.jpeg8_decode(AE._encode(src[y:y + 512, x:x + 512])) for x in (0, 512)])
                 for y in (0, 512)]).astype(int)                     # as the export's JPEG leaves it
d_ref = float(np.abs(features.read_rgb(ref, x0, y0, s_, s_, A.mpp).astype(int) - src).mean())
d_cp = float(np.abs(features.read_rgb(cp, x0, y0, s_, s_, A.mpp).astype(int) - src).mean())
check("... the reference as it was, and the copy on top of it (apart from JPEG, under 1 level of 255)",
      d_ref < 0.5 and d_cp < 1, (round(d_ref, 2), round(d_cp, 2)))
a = store.get(a["id"])
check("... the export's time kept for the next estimate", (a["report"].get("exports") or [{}])[-1].get("mpx", 0) > 0,
      a["report"].get("exports"))
dlg = AH.ExportDialog.__mro__[1](a, win)
dlg.folder = str(out)
dlg._update()
check("... and choosing that folder again says the files there would be replaced",
      not dlg.replaces.isHidden() and dlg.replaces.text() == "Replaces 2 files there", dlg.replaces.text())
dlg.checks[0].setChecked(False)
dlg.checks[1].setChecked(False)
check("... nothing ticked: Export grayed out", not dlg.ok.isEnabled(), dlg.problem.text())
dlg.close()
before = {p.name: p.stat().st_mtime for p in out.iterdir()}
which[0] = [1]
win.align.export(a)
job = win.align.job
job.cancel()
wait_job(60)
check("Cancel: stops, nothing half-written left, the files already there untouched",
      win.align.job is None and not (out / AE.PART).exists()
      and {p.name: p.stat().st_mtime for p in out.iterdir()} == before, sorted(p.name for p in out.iterdir()))
if win.align.report is not None:
    win.align.report.close()

for n, ok, info in res:
    print(("PASS " if ok else "FAIL ") + n + (f"  [{info}]" if info not in ("", None) else ""))
print(f"{sum(ok for _, ok, _ in res)}/{len(res)} passed")
shutil.rmtree(tmp, ignore_errors=True)
sys.stdout.flush()
leave(0)
