"""Checks: the Explore tab's clusters, similar tissue, slide labels and slide prediction, on synthetic embeddings
written for real sample slides (no backbone, no graphics card: quick). Each slide's grid has three kinds of
"tissue" (left, middle, right thirds); labeled slides carry a slide-wide shift by their class."""
import os
import sys
import tempfile
import time
os.environ.setdefault("DIVA_DATA", tempfile.mkdtemp(prefix="diva_explore_"))
sys.path.insert(0, sys.argv[1])
import json
import numpy as np
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from workbench import theme, features as F, embed_tools as ET
from workbench.app import MainWindow
app = QApplication([]); theme.apply(app)
from workbench.dialogs import settings
OPEN0 = settings().value("explore/open")           # (the real registry: put back at the end)
res = []


def wait(ms):
    end = time.perf_counter() + ms / 1000
    while time.perf_counter() < end:
        app.processEvents()
        time.sleep(0.01)


def wait_job(limit=60):
    t0 = time.perf_counter()
    wait(100)
    while (win.pca_job is not None or win.jobs.busy()) and time.perf_counter() - t0 < limit:
        wait(50)
    wait(200)
    return time.perf_counter() - t0


rng = np.random.default_rng(1)
BASES = rng.normal(0, 1, (3, F.DIM)).astype(np.float32)
SHIFT = rng.normal(0, 1, F.DIM).astype(np.float32)


def fake_embed(win, s, shift=0.0, gw=60, gh=36):
    """Write embeddings for slide `s` at the coarse scale: three tissue kinds by thirds, plus a slide-wide shift."""
    mpp = max(1.0, s.mpp or 0.5)
    key = win._cell_key(s)
    f16, meta = F.emb_paths(key, mpp)
    f16.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = np.mgrid[0:gh, 0:gw]
    rows, cols = rows.ravel().astype(np.int32), cols.ravel().astype(np.int32)
    kind = np.minimum(cols * 3 // gw, 2)
    X = BASES[kind] * 3 + rng.normal(0, 1, (len(kind), F.DIM)).astype(np.float32) + shift * SHIFT
    X = X.astype(np.float16)
    F.release_maps()                                    # (an earlier read may have the file mapped, as DIVA does)
    X.tofile(f16)
    Xd = X.astype(np.float64)
    np.savez(meta, rows=rows, cols=cols, frac=np.ones(len(rows), np.float16), sum=Xd.sum(0), xtx=Xd.T @ Xd,
             info=json.dumps({"gw": gw, "gh": gh, "px": 16 * mpp / (s.mpp or 0.5), "mpp": mpp, "n": len(rows),
                              "kept": len(rows), "model": F.MODEL_NAME, "slide": s.name, "created": time.time(),
                              "step": F.STEP, "mask": F.TISSUE_AUTO}))
    return kind


win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); QTest.qWait(300)
ex = win.tools.explore
heads = [f.title_text for f in (ex.llm_fold, ex.embed_fold, *ex.folds)]
res.append(("sections named, every one folded at start", heads == ["LLM assistant", "Create embeddings", "PCA feature map",
            "K-means clustering", "Morphology search", "MIL classifier"]
            and not any(f.is_open() for f in (ex.llm_fold, ex.embed_fold, *ex.folds)), heads))
host = win.explore
slides = sorted(win._library_slides(), key=lambda s: s.name)
a = next(s for s in slides if s.name == "CMU-1-Small-Region.svs")
win.open_slide(a); QTest.qWait(300)
win.tools.tabs.setCurrentWidget(ex); QTest.qWait(100)
res.append(("no embeddings: every analysis grayed out", not any(b.isEnabled() for b in ex.run_buttons),
            [b.text() for b in ex.run_buttons if b.isEnabled()]))
kind_a = fake_embed(win, a)
ex.refresh()
res.append(("embeddings there: Run, Pick example, Search on", ex.cl_run.isEnabled() and ex.sim_pick.isEnabled()
            and ex.sim_run.isEnabled(), ex.emb_status.text()))

# ---- clusters
ET_fit = ET.fit_clusters([F.load_embeddings(win._cell_key(a), max(1.0, a.mpp))], 3)
res.append(("k-means finds the three kinds", len(set(ET.assign(ET_fit, F.load_embeddings(win._cell_key(a), max(1.0, a.mpp)))[kind_a == 0])) == 1,
            ET_fit["k"]))
fold = next(f for f in ex.folds if f.title_text == "K-means clustering")
fold.set_open(True)
ex.cl_k.setCurrentText("3")
ex.cl_run.click()
secs = wait_job()
r = win.shown_run(a)
res.append(("Run: a clusters run on the slide, shown, its clustering saved", r is not None and r["kind"] == "clusters"
            and len(win.embed_store.items("clusters")) == 1 and win.viewer.result is not None,
            (r and r["kind"], f"{secs:.1f} s", ex.status.text())))
sh = [c["share"] for c in r["summary"]["classes"]]
res.append(("three clusters of about a third each", len(sh) == 3 and all(abs(x - 1 / 3) < 0.05 for x in sh), sh))
res.append(("the list shows them with shares", ex.cl_list.topLevelItemCount() == 3
            and ex.cl_list.topLevelItem(0).text(1).endswith("%"), ex.cl_list.topLevelItem(0).text(1)))
cid = r["record"]["clustering"]["id"]
prof = host._clustering(cid)
prof2 = dict(prof); prof2["names"] = ["Tumor"] + list(prof["names"][1:])
host._restyle(prof2)
r = win.shown_run(a)
res.append(("rename: the run's summary and the list follow", r["summary"]["classes"][0]["name"] == "Tumor"
            and ex.cl_list.topLevelItem(0).text(0) == "Tumor", r["summary"]["classes"][0]["name"]))
host.set_cluster_shown(1, False)
img = win.viewer.result["image"]
res.append(("unticking a cluster hides it on the slide", (img[:, :, 3] == 0).sum() > img.shape[0] * img.shape[1] * 0.25,
            int((img[:, :, 3] == 0).sum())))
host.set_cluster_shown(1, True)
host.examples(0)
dlg = next((w for w in app.topLevelWidgets() if w.isVisible() and "Examples" in w.windowTitle()), None)
from PySide6.QtWidgets import QToolButton
n_pics = len([b for b in dlg.findChildren(QToolButton) if b.iconSize().width() > 50]) if dlg else 0
res.append(("Show examples: 12 pictures of the cluster", n_pics == 12, n_pics))
if dlg:
    dlg.close()
host.merge(0, 2)
r = win.shown_run(a)
sh = [c["share"] for c in r["summary"]["classes"]]
res.append(("merge: two clusters left, the merged one about two thirds", len(sh) == 2 and abs(max(sh) - 2 / 3) < 0.05, sh))
doc = win.annotation_doc(a)
n0 = len(doc.layers)
win.review.make_layers(r, picked=[0])
res.append(("Make layer: the cluster as a layer", len(doc.layers) == n0 + 1 and doc.layers[-1].annos, doc.layers[-1].name))
rows = [(a.name, [c["share"] for c in r["summary"]["classes"]])]
path = os.path.join(os.environ["DIVA_DATA"], "table.csv")
from workbench.explore_host import write_table_csv
write_table_csv(path, host._clustering(cid), rows)
res.append(("slides table CSV", open(path, encoding="utf-8-sig").read().count("\n") == 3, ""))

# ---- similar tissue
fold = next(f for f in ex.folds if f.title_text == "Morphology search")
fold.set_open(True)
tok = F.load_embeddings(win._cell_key(a), max(1.0, a.mpp))
px = tok["px"]
x, y = 5.5 * px, 10.5 * px                              # in the left third (kind 0)
t0 = time.perf_counter()
host.example_at(x, y)
while host._sim is None and time.perf_counter() - t0 < 5:     # worked out on its own thread
    wait(10)
sm = host._sim
res.append(("a click is the example: heat map shown (its own thread, the window kept going)", sm is not None
            and win.viewer.result is not None and "1 patch" in ex.sim_note.text(),
            (ex.sim_note.text(), f"{(time.perf_counter() - t0) * 1000:.0f} ms")))
U = np.asarray(F.token_feats(tok), np.float32)
U = U - U.mean(0)
U /= np.linalg.norm(U, axis=1, keepdims=True)
q = sm["q"] / np.linalg.norm(sm["q"])
res.append(("the one-pass similarity is the plain formula's", float(np.abs(sm["sim"] - U @ q).max()) < 1e-4,
            float(np.abs(sm["sim"] - U @ q).max())))
hot = sm["sim"][kind_a == 0].mean() > sm["sim"][kind_a != 0].mean() + 0.3
res.append(("the same kind of tissue is the most similar", hot,
            (float(sm["sim"][kind_a == 0].mean()), float(sm["sim"][kind_a != 0].mean()))))
ex.sim_slider.setValue(50)
wait(80)                                                # (redrawn at most every 30 ms)
same = np.array_equal(win.viewer.result["image"], ET.sim_image(tok, sm["sim"], sm["lo"], sm["hi"], host._threshold()))
res.append(("Show above: the prepared pictures give the same heat map as drawing it", same, ""))
mask = ET.sim_mask(tok, sm["sim"], host._threshold())
res.append(("Show above outlines that tissue", mask[:, :18].mean() > 0.9 and mask[:, 22:].mean() < 0.05,
            (float(mask[:, :18].mean()), float(mask[:, 22:].mean()))))
n0 = len(doc.layers)
host.similar_layer()
res.append(("Make layer: a layer of the outlined tissue", len(doc.layers) == n0 + 1, doc.layers[-1].name))
host.keep_similar()
r = win.shown_run(a)
res.append(("Keep: an analysis run of kind similar", r is not None and r["kind"] == "similar", r and r["kind"]))
b = next(s for s in slides if s.name == "CMU-1.svs")
fake_embed(win, b)
ex.set_checked([a, b])
host.search_slides([a, b])
wait_job()
dlg = host._results_dlg
res.append(("Search: a results window, both slides ranked, each with its heat map picture",
            dlg is not None and dlg.isVisible() and dlg.table.topLevelItemCount() == 2 and len(host._hits) == 2
            and not dlg.table.topLevelItem(0).icon(0).isNull() and ex.sim_results.isVisible(),
            [(h[0].name, round(h[1], 2)) for h in host._hits]))
for _ in range(2):                                       # twice: the example's text says "like" once
    host.open_hit([h[0] for h in host._hits].index(b))
    wait(300)
res.append(("double-click a hit: that slide opens with its heat map", win.active is b and win.viewer.result is not None
            and host._sim["slide"] is b and ex.sim_note.text().count("like") == 1, (win.active.name, ex.sim_note.text())))
host.go_to_example()
wait(300)
res.append(("Go to example: its own slide, with its heat map", win.active is a and host._sim["slide"] is a
            and "like" not in ex.sim_note.text(), (win.active.name, ex.sim_note.text())))
dlg.close()

# ---- a saved clustering runs at its own scale; Inside: slides without the layer are left out
ex.scale_combo.setCurrentIndex(1)                        # fine: the saved clustering was made at coarse
host.run_clusters([a], cid, 3, True, ex.scale())
wait_job()
r = win.shown_run(a)
ex.scale_combo.setCurrentIndex(0)
res.append(("a saved clustering runs at the scale it was made at", r["kind"] == "clusters" and r["record"]["mpp"] == 1.0,
            r["record"].get("mpp")))
lay = doc.layers[-1].name                                # the similar-tissue layer made above, on slide a only
ex.inside_combo.fill()
i = ex.inside_combo.findData(lay)
ex.inside_combo.setCurrentIndex(i)
c = next(s for s in slides if s.name == "CMU-3.svs")
kept_ = win.embed_slides_ok([a, c], "coarse")
res.append(("Inside a layer: the mask id says so; a slide without it (and no embeddings) left out",
            i > 0 and "inside" in win._mask_spec()[3] and kept_ == [a], (i, win._mask_spec()[3], [s.name for s in kept_])))
ex.inside_combo.setCurrentIndex(0)

# ---- MIL engine: each group has its own tissue (a fifth of each slide) among tissue both share
SHARED, OWN = BASES[0] * 3, (BASES[1] * 3, BASES[2] * 3)
S_, y_ = [], []
for i in range(12):
    c = i % 2
    n_own = 0 if i == 10 else 400                       # slide 10: shared tissue only (should be Inconclusive)
    X = np.concatenate([SHARED + rng.normal(0, 1, (2000 - n_own, F.DIM)), OWN[c] + rng.normal(0, 1, (n_own, F.DIM))])
    S_.append(X.astype(np.float32)); y_.append(c)
y_ = np.array(y_)
t0 = time.perf_counter()
mm = ET.train(S_, y_, ["A", "B"], shuffles=2)
secs = time.perf_counter() - t0
cut = np.array(mm["cut"], np.float32)
shared_spec = (ET.specific(ET.class_scores(mm["head"], SHARED + rng.normal(0, 1, (4000, F.DIM)).astype(np.float32)), cut) >= 0).mean()
own_spec = [(ET.specific(ET.class_scores(mm["head"], OWN[c] + rng.normal(0, 1, (2000, F.DIM)).astype(np.float32)), cut) == c).mean()
            for c in (0, 1)]
W_ = mm["head"]["W"]
res.append(("MIL: a patch is cut to 32 numbers, folded into one weighted sum of its 384",
            W_.shape == (F.DIM, 2) and mm["dims"] == 32 and mm["l2"] == 1.0, (W_.shape, mm.get("dims"), mm["l2"])))
three = ET._fit(S_[:9], np.arange(9) % 3, list(range(9)), 3)
res.append(("MIL: three values fit too", three["W"].shape == (F.DIM, 3) and np.isfinite(three["W"]).all(), three["W"].shape))
res.append(("MIL: tissue both groups share is left gray (not specific)", shared_spec < 0.05, f"{shared_spec:.3f}"))
res.append(("MIL: each group's own tissue is specific to it", min(own_spec) > 0.8, own_spec))
calls = [ET.call(np.array(s)) for s in mm["shares"]]
res.append(("MIL: cross-validated calls right (slide 10, shared tissue only, isn't counted)",
            all(calls[i] == y_[i] for i in range(12) if i != 10) and mm["right"] == 11, (calls, mm["right"])))
# (left out of its fold, slide 10 leans a little to the other value: the fold's own tissue is out of balance without
#  it, so it can pass 2 %. What a user classifies is a new slide, by the model of every slide:)
def new_call(own):
    X = np.concatenate([SHARED + rng.normal(0, 1, (2000 - (400 if own is not None else 0), F.DIM)),
                        OWN[own or 0] + rng.normal(0, 1, (400 if own is not None else 0, F.DIM))]).astype(np.float32)
    return ET.call(ET.specific_shares(ET.specific(ET.class_scores(mm["head"], X), cut), 2))
news = [[new_call(o) for _ in range(5)] for o in (None, 0, 1)]
res.append(("MIL: new slides of shared tissue only are Inconclusive, those with a value's tissue called it",
            news == [[-1] * 5, [0] * 5, [1] * 5], news))
res.append(("MIL: AUC well above the shuffled-label chance", mm["auc"] > 0.9 and mm["chance_auc"] < 0.8,
            (mm["auc"], mm["chance_auc"])))
res.append(("MIL: trains in seconds (12 slides x 2,000 patches, 3 rounds of cross-validation)", secs < 30, f"{secs:.1f} s"))

# ---- slide labels and MIL classification
win.embed_store.add("prediction", {"head": {"W": np.zeros((F.DIM, 2), np.float32)}, "classes": ["x", "y"], "auc": 1.0},
                    "old slide-mean model")       # (DIVA < 0.9: not MIL, left out of the list)
win.open_slide(a); wait(200)
labelled = [s for s in slides if s.name not in (a.name,)][:12]
st = win.slide_labels
for i, s in enumerate(labelled):
    cls = i % 2
    fake_embed(win, s, shift=1.5 if cls else -1.5)
    st.set([win._cell_key(s)], "Response", "Responder" if cls else "Non-responder")
st.set([win._cell_key(labelled[0]), win._cell_key(labelled[2])], "Patient", "P1")
fake_embed(win, a, shift=1.5)
res.append(("labels: the field listed, counts shown, Train on", ex.pr_field.currentText() == "Response"
            and "12 slides" in ex.pr_counts.text() and ex.pr_train.isEnabled(), ex.pr_counts.text()))
res.append(("an old slide-mean model isn't offered", ex.pr_model.currentData() is None
            and ex.pr_model.currentText() == "None trained yet", ex.pr_model.currentText()))
fold = next(f for f in ex.folds if f.title_text == "MIL classifier")
fold.set_open(True)
ex.pr_train.click()
wait_job()
ms = host._models()
res.append(("Train: a MIL model saved, checked by cross-validation", len(ms) == 1 and "AUC" in ex.pr_result.text()
            and "calls right" in ex.pr_result.text(), ex.pr_result.text()))
m = win.embed_store.get(ms[0][0])
res.append(("the model separates the classes (AUC well above chance)", m["auc"] > 0.9 and m["chance_auc"] < 0.8,
            (m["auc"], m["chance_auc"])))
ex.refresh()
ex.pr_run.click()
wait_job()
r = win.shown_run(a)
summ = (r or {}).get("summary") or {}
shares = {c["name"]: c["share"] for c in summ.get("classes", [])}
res.append(("Classify: a run with the call, each value's specific tissue and its map", r is not None
            and r["kind"] == "prediction" and summ.get("predicted") == "Responder"
            and shares.get("Responder", 0) > 0.5 > shares.get("Non-responder", 1) and win.viewer.result is not None,
            summ))
win.tools.tabs.setCurrentWidget(win.tools.results); wait(200)
res.append(("Review tab shows the call (not trained on this slide: no warning)",
            "Call: Responder" in win.tools.results.total.text() and "optimistic" not in win.tools.results.total.text(),
            win.tools.results.total.text()))
# folds fold, the tab stays inside the panel
ex.folds[0].set_open(True)
res.append(("one analysis open at a time", sum(f.is_open() for f in ex.folds) == 1, ""))
for f in ex.folds:
    f.set_open(True)
    wait(50)
    res.append((f"'{f.title_text}' open: the tab fits 250 px", ex.widget().minimumSizeHint().width() <= 250,
                ex.widget().minimumSizeHint().width()))
if OPEN0 is None:
    settings().remove("explore/open")
else:
    settings().setValue("explore/open", OPEN0)
for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name, "|", info)
app.quit()
