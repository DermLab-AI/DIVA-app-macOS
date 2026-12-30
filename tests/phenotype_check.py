"""Phenotyper regression checks. Also runs via python -m unittest tests.phenotype_check."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

if __name__ == "__main__" and len(sys.argv) > 1:
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))

if not os.environ.get("DIVA_DATA"):                # never the person's own data (Documents/DIVA)
    os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_phenotype_")

from workbench import cells, phenotype as p, phenotype_worker


def read(x, y, w, h):
    yy, xx = np.mgrid[y:y+h, x:x+w]
    return np.stack((xx % 256, yy % 256, (xx + yy) % 256), axis=-1).astype(np.uint8)


class PhenotypeCheck(unittest.TestCase):
    def test_human_labels(self):
        c = cells.CellSet.from_points('test', 512, 512, [1, 2, 3, 4], [1]*4,
                                      [0, 0, 0, 0], [1]*4)
        c.edit([1, 2], cls=1)
        c.edit([2], delete=True)
        c.edit([3], cls=2)
        c.classes[2][3] = True
        addition = c.add_cell(5, 1, 0)
        xy, labels = p.human_labels(c)
        np.testing.assert_array_equal(xy, [[2, 1], [5, 1]])
        self.assertEqual(labels, [c.classes[1][0], c.classes[0][0]])
        addition.apply()
        self.assertEqual(len(p.human_labels(c)[1]), 1)
        addition.apply()
        self.assertEqual(len(p.human_labels(c)[1]), 2)

    def test_a_phenotype_run_gets_classes_of_its_own(self):
        c = cells.CellSet.from_points('test', 512, 512, [10, 20, 30], [10] * 3, [0, 0, 0], [1] * 3,
                                      classes=[["Tumor", "#ff0000", True, False]])
        c.edit([0], cls=0, confirm_class=True)   # a person's label
        c.edit([1], delete=True)
        before, classes_before = c.data.copy(), [list(k) for k in c.classes]
        added, step = c.add_predictions(
            [10, 20, 30.2, 100], [10, 10, 10, 100], [1, 1, 1, 0], [("tumor", "#00ff00"), ("Immune", "#0000ff")],
            [.9, .8, .7, .6], 1)
        self.assertEqual(added, 4)                   # every point, where dots and deleted ones already are too
        self.assertEqual([k[0] for k in c.classes], ["Tumor", "tumor (run 1)", "Immune"])     # not mixed with a person's
        np.testing.assert_array_equal(c.data[:3], before)
        self.assertEqual(c.data["cls"][3:].tolist(), [2, 2, 2, 1])
        self.assertEqual(len(p.human_labels(c)[1]), 1)
        redo = step.apply()
        np.testing.assert_array_equal(c.data, before)
        self.assertEqual([list(k) for k in c.classes], classes_before)
        redo.apply()
        self.assertEqual((len(c.data), c.class_of_run(1) is not None), (7, True))

    def test_each_detector_run_is_a_class_and_deleted_dots_hold_nothing_back(self):
        c = cells.CellSet.from_points('test', 512, 512, [], [], [], [], classes=[])
        c.mpp = 0.5
        x, y = [100, 200, 300], [100] * 3
        n, _ = c.add_nuclei(x, y, [1] * 3, "Run 1", 1)
        c.edit(c.rows_of_class(0), delete=True)
        n2, _ = c.add_nuclei(x, y, [1] * 3, "Run 2", 2)
        self.assertEqual((n, n2, len(c.rows_of_class(1))), (3, 3, 3))
        self.assertIsNone(c.class_of_run(1))         # emptied: it can be brought in again
        c.add_nuclei(x, y, [1] * 3, "Run 3", 3)
        self.assertEqual([k[2] for k in c.classes], [True, False, True])     # the run under it is hidden
        self.assertEqual(c.counted()[:3].tolist(), [True, False, True])      # ... and not counted
        step = c.remove_class(1)
        self.assertEqual((c.live_classes(), len(c.rows_of_class(1))), ([0, 2], 0))
        step.apply()
        self.assertEqual((c.live_classes(), len(c.rows_of_class(1))), ([0, 1, 2], 3))

    def test_tile_matches_crop(self):
        xy = np.array([[193, 192], [0, 0], [188, 0], [4, 8], [191, 1]])
        model = p.Classifier(('a', 'b'), p.network(2))
        actual = model.predict(read, xy, 1)
        centres = np.rint(xy / p.STRIDE).astype(int) * p.STRIDE
        crops = np.array([read(x-p.RADIUS, y-p.RADIUS, p.PATCH, p.PATCH) for x, y in centres])
        with torch.inference_mode():
            expected = model.net(p._tensor(crops))[:, :, 0, 0].softmax(dim=1).numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-5)
        self.assertEqual(model.predict(read, xy[:0], 1).shape, (0, 2))

    def test_fit_and_cancel(self):
        xy = np.array([[0, 0], [16, 16], [220, 50], [250, 80]])
        sources = [(read, xy, 1, ['a', 'a', 'b', 'b'])]
        with self.assertRaises(InterruptedError):
            p.fit(sources, epochs=1, cancel=lambda: True)
        model = p.fit(sources, epochs=1)
        self.assertEqual(model.classes, ('a', 'b'))
        probs = model.predict(read, xy, 1)
        self.assertEqual(probs.shape, (4, 2))
        np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-6)

    def test_area_split_leaves_a_crop_width_between_train_and_validation(self):
        xy = np.array([[x, 120] for x in (60, 76, 96, 112, 232, 248, 260, 280, 398, 412, 426, 444)])
        sources = [(read, xy, 1, ["a", "b"] * (len(xy) // 2))]
        train, valid, label = p.validation_split(sources, ["a", "b"], .5, "areas")
        self.assertEqual(label, "held-out areas")
        self.assertEqual(set(train[0][3]), {"a", "b"})
        self.assertEqual(set(valid[0][3]), {"a", "b"})
        tc, vc = (np.rint(split[0][1] / p.STRIDE) * p.STRIDE for split in (train, valid))
        self.assertTrue((np.abs(tc[:, None] - vc[None, :]).max(axis=2) > 2 * p.RADIUS).all())
        self.assertLess(len(tc) + len(vc), len(xy), "the test must exercise the boundary guard")

    def test_whole_slide_split_keeps_sources_disjoint(self):
        other_read = lambda *args: read(*args)
        xy = np.array([[64, 64], [128, 64], [192, 64], [256, 64]])
        sources = [(read, xy, 1, ["a", "b"] * 2), (other_read, xy, 1, ["b", "a"] * 2)]
        train, valid, label = p.validation_split(sources, ["a", "b"], .5, "slides")
        self.assertEqual(label, "whole slides")
        self.assertEqual(len(train), len(valid))
        self.assertEqual(len(valid), 1)
        self.assertIsNot(train[0][0], valid[0][0])
        np.testing.assert_array_equal(train[0][1], xy)
        np.testing.assert_array_equal(valid[0][1], xy)

    def checkpoint_run(self, losses, copied=False):
        from workbench.train_host import PhenotypeTrainJob

        xy = np.array([[64, 64], [128, 64], [192, 64], [256, 64]])
        names = ["a", "b", "a", "b"]
        first = SimpleNamespace(path=Path("first.svs"), open=lambda: None, error=None)
        second = SimpleNamespace(path=Path("first.svs" if copied else "second.svs"), open=lambda: None, error=None)
        job = PhenotypeTrainJob({"val_mode": "slides"}, [(first, xy, names), (second, xy, names)], ["a", "b"], None)
        saved, errors = [], []
        job.finished.connect(lambda *result: saved.append(result))
        job.failed.connect(errors.append)

        def worker(samples, on_device, on_epoch):
            valid = samples[5]
            if copied:
                self.assertEqual(len(valid), 0)
            else:
                self.assertEqual(len(valid), len(xy))
            on_device("CPU")
            for epoch, val in enumerate(losses, 1):
                weights = {"bias": np.array([epoch], np.float32)}
                scores = {"validation_cells": len(valid), "accuracy": epoch / 10}
                on_epoch(epoch, 1 / epoch, val, scores, weights)
            self.assertFalse(job.finish_now())

        with patch.object(p, "slide_reader", return_value=(read, 1)), patch.object(job, "_train_worker", worker):
            job._run()
        if errors:
            return errors
        self.assertEqual(len(saved), 1)
        return saved[0]

    def test_stop_picks_the_lowest_finite_loss_even_if_later_epochs_are_worse(self):
        head, curve, metrics = self.checkpoint_run([np.nan, .4, .2, .5, .2])
        self.assertEqual(metrics["saved_epoch"], 3)
        self.assertEqual(metrics["validation_loss"], .2)
        self.assertEqual(metrics["accuracy"], .3)
        self.assertEqual(curve["checkpoint"]["epoch"], 3)
        np.testing.assert_array_equal(head["bias"], [3])

    def test_stop_keeps_latest_weights_without_finite_validation(self):
        head, curve, metrics = self.checkpoint_run([np.nan, np.inf, None])
        self.assertEqual((curve["checkpoint"]["epoch"], curve["checkpoint"]["of"]), (3, "train"))   # (the last one is the saved one)
        self.assertEqual(metrics["saved_epoch"], 3)
        np.testing.assert_array_equal(head["bias"], [3])

    def test_linked_library_copies_do_not_count_as_separate_slides(self):
        # Two library entries of one image: no whole-slide holdout, so the job stops (the tab asks first).
        errors = self.checkpoint_run([None, None], copied=True)
        self.assertEqual(len(errors), 1)
        self.assertTrue(errors[0].startswith("No separate labeled slides"))

    @patch.object(torch.backends.mps, "is_available", return_value=False)
    def test_training_refuses_the_cpu_if_pytorch_cannot_run_on_the_gpu(self, _mps):
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(p, "network", side_effect=RuntimeError("test GPU probe failure")), \
                patch.object(phenotype_worker, "_send") as event, \
                self.assertRaisesRegex(RuntimeError, "CUDA"):
            phenotype_worker._device(2)
        self.assertIn("test GPU probe failure", event.call_args.kwargs["note"])
        with patch.object(torch.cuda, "is_available", return_value=False), \
                self.assertRaisesRegex(RuntimeError, "CUDA"):
            phenotype_worker._device(2)

    @unittest.skipIf(torch.cuda.is_available(), "this environment's PyTorch has CUDA")
    def test_area_segmentation_refuses_to_train_on_the_cpu(self):
        import subprocess
        import tempfile
        from workbench import deep_train

        with tempfile.TemporaryDirectory() as folder:
            # Explicitly simulate an unavailable GPU even on a Mac with a working Metal device.
            no_gpu = ("import sys, torch, runpy; sys.argv.pop(0); "
                      "torch.backends.mps.is_available = torch.cuda.is_available = lambda: False; "
                      "runpy.run_path(sys.argv[0], run_name='__main__')")
            done = subprocess.run([sys.executable, "-c", no_gpu, deep_train.__file__, folder, str(Path(folder) / "d.onnx"), "1"],
                                  capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 4)
        self.assertIn(deep_train.NO_CUDA, done.stderr)

    def test_onnx_run_matches_pytorch(self):
        torch.manual_seed(3)
        model = p.Classifier(("a", "b", "c"), p.network(3).eval())
        xy = np.random.default_rng(0).uniform(0, 600, (60, 2))
        runner = p.Classifier.from_weights(model.classes, model.weights())
        self.assertIsNone(runner.net)
        centres = np.rint(xy / p.STRIDE).astype(int) * p.STRIDE
        crops = np.array([read(x-p.RADIUS, y-p.RADIUS, p.PATCH, p.PATCH) for x, y in centres])
        with torch.inference_mode():
            expected = model.net(p._tensor(crops))[:, :, 0, 0].softmax(dim=1).numpy()
        np.testing.assert_allclose(runner.predict(read, xy, 1), expected, atol=1e-5)

    def test_colour_variation_changes_colour_but_keeps_the_range(self):
        x = torch.rand(8, 3, 9, 9)
        y = p.colour_jitter(x, np.random.default_rng(0))
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(bool(((y >= 0) & (y <= 1)).all()))
        self.assertGreater(float((y - x).abs().mean()), 1e-3)
        self.assertLess(float((y - x).abs().mean()), 0.1)

    def test_training_goes_on_until_stopped_even_when_the_loss_stops_improving(self):
        rng = np.random.default_rng(1)
        patches = rng.integers(0, 255, (16, p.PATCH, p.PATCH, 3), dtype=np.uint8)
        labels = rng.integers(0, 2, 16)               # nothing to learn: it levels off quickly
        seen, last = [], 40
        with patch.object(p, "PATIENCE_STEPS", 1), patch.object(p, "MIN_PATIENCE", 3):
            p.fit_samples(("a", "b"), patches, labels, np.bincount(labels), patches[:0], labels[:0],
                          on_epoch=lambda e, _n, tl, vl, m, _c: seen.append(m) or e == last)
        self.assertEqual(len(seen), last)
        self.assertTrue(all("why" not in m for m in seen))
        self.assertIn("not improving", [m["state"] for m in seen])
        with patch.object(p, "MAX_STEPS", 5):         # the safety limit
            seen.clear()
            p.fit_samples(("a", "b"), patches, labels, np.bincount(labels), patches[:0], labels[:0],
                          on_epoch=lambda e, _n, tl, vl, m, _c: seen.append(m) and False)
        self.assertEqual((len(seen), seen[-1].get("why")), (5, "limit"))

    def test_more_painted_cells_are_read_with_fewer_classes(self):
        self.assertEqual(p.per_class_limit(2), p.MAX_CROPS // 2)
        self.assertEqual(p.per_class_limit(16), max(1000, p.MAX_CROPS // 16))

    def test_every_slide_counts_alike(self):
        slides = np.repeat([0, 1], [900, 100])
        q = p.slide_repeats(slides)
        self.assertAlmostEqual(q[slides == 0].sum(), 500)
        self.assertAlmostEqual(q[slides == 1].sum(), 500)
        np.testing.assert_allclose(p.slide_repeats(np.zeros(7)), 1)
        few = np.repeat([0, 1], [10_000, 10])        # a handful of dots is not repeated without end
        q = p.slide_repeats(few)
        self.assertAlmostEqual(q[-1] / q[0], p.MAX_REPEAT)
        self.assertEqual(p._fair_share([20_000, 30], 10_000), [9970, 30])
        xy = np.array([[64 * i, 64] for i in range(40)])
        many = (read, xy, 1, ["a", "b"] * 20)
        samples = p.prepare_samples([many, (read, xy[:4], 1, ["a", "b"] * 2)], max_per_class=10)
        self.assertEqual(np.bincount(samples[6]).tolist(), [16, 4])     # the small slide is read whole

    def test_batch_norm_is_merged_into_the_saved_weights_and_back(self):
        torch.manual_seed(5)
        net = p.training_network(2)
        x = torch.rand(6, 3, p.PATCH, p.PATCH)
        net(x)                                       # moves the running statistics
        net.eval()
        head = p.plain_weights(net)
        p.validate_head(head, ["a", "b"])
        plain = p.network(2).eval()
        plain.load_state_dict({k: torch.from_numpy(v) for k, v in head.items()})
        with torch.inference_mode():
            np.testing.assert_allclose(plain(x).numpy(), net(x).numpy(), atol=1e-4)
        again = p.training_network(2)                # training on from saved weights starts where they are
        p._load_plain(again, head, (x.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8), "cpu")
        with torch.inference_mode():
            np.testing.assert_allclose(again.eval()(x).numpy(), plain(x).numpy(), atol=2e-2)
            np.testing.assert_allclose(p.plain_weights(again)["0.weight"], head["0.weight"], atol=1e-4)

    def test_cut_off_decides_two_class_calls(self):
        prob = np.array([[0.7, 0.3], [0.4, 0.6], [0.25, 0.75]], np.float32)
        labels, score = p.call(prob)
        np.testing.assert_array_equal(labels, [0, 1, 1])
        model = {"classes": [{"name": "neg"}, {"name": "pos"}], "cutoff": {"class": "pos", "at": 70}}
        labels, score = p.call(prob, p.cutoff_of(model))
        np.testing.assert_array_equal(labels, [0, 0, 1])
        np.testing.assert_allclose(score, [0.7, 0.4, 0.75])
        self.assertIsNone(p.cutoff_of({"classes": [{"name": "a"}, {"name": "b"}, {"name": "c"}],
                                       "cutoff": {"class": "a", "at": 70}}))


if __name__ == "__main__":
    class RunnerResult(unittest.TextTestResult):
        def addSuccess(self, test):
            super().addSuccess(test)
            self.stream.writeln(f"PASS {test._testMethodName}")

    runner = unittest.TextTestRunner(stream=sys.stdout, verbosity=0, resultclass=RunnerResult)
    unittest.main(argv=[sys.argv[0]], testRunner=runner)

