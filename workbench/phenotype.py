"""Small phenotype CNN for already detected nuclei.

Training uses small crops (PyTorch, CUDA, in phenotype_worker.py); running goes through ONNX Runtime (DirectML,
else the CPU) and reuses convolutions across a tile. Both
sample the same stride-4 grid and use the same 57-pixel receptive field. No
boxes, masks, per-cell resizing, or segmentation decoder are needed.
"""
from dataclasses import dataclass

from itertools import count
import threading

import numpy as np

ENCODER = "phenotype-cnn-v1"
MPP = 0.5
STRIDE = 4
RADIUS = 28
PATCH = 2 * RADIUS + 1
TILE = 192  # core size in model pixels; must be divisible by STRIDE
MAX_CROPS = 20_000            # training reads at most this many labeled cells (about 200 MB of crops), split
                              # between the classes, at least 1,000 a class
JITTER_SCALE = 0.10           # color variation while training: each crop's optical density per channel times
JITTER_SHIFT = 0.03           # 1 ± this, plus ± this (stain strength and hue differ between labs and scanners)
LR = 0.001
LEVEL_REL, LEVEL_ABS = 0.01, 5e-4   # a loss this much under the best so far (relative, and at least absolute) improves
PATIENCE_STEPS = 1500         # after this many batches (and at least MIN_PATIENCE epochs) without improving the
MIN_PATIENCE = 3              # learning rate drops once; training goes on until the person stops it
MAX_STEPS = 200_000           # ... or for this many batches: a safety limit
MAX_REPEAT = 100              # balancing slides, no cell is seen more than this many times as often as another
LAYERS = ((12, 5, 2, 1), (16, 3, 2, 1), (24, 3, 1, 1), (24, 3, 1, 2), (24, 3, 1, 3))


def cutoff_of(model):
    """(class index, fraction) of a two-class phenotyper's cut-off, or None (the likelier class wins)."""
    names = [c["name"] for c in model.get("classes") or []]
    c = model.get("cutoff")
    if len(names) != 2 or not c or c.get("class") not in names:
        return None
    return names.index(c["class"]), float(c.get("at", 50)) / 100


def call(prob, cutoff=None):
    """(class, its probability) for each row of `prob`. With a cut-off (k, t), class k at probability t or more,
    else the other class (two classes only); without, the likelier class."""
    prob = np.asarray(prob, np.float32)
    if cutoff is not None and prob.shape[1] == 2:
        k, t = cutoff
        labels = np.where(prob[:, k] >= t, k, 1 - k).astype(np.uint8)
    else:
        labels = prob.argmax(axis=1).astype(np.uint8)
    return labels, prob[np.arange(len(prob)), labels] if len(prob) else np.zeros(0, np.float32)


def network(classes):
    from torch import nn

    layers = []
    channels = 3
    for width, kernel, stride, dilation in LAYERS:
        layers.extend((nn.Conv2d(channels, width, kernel, stride, dilation=dilation), nn.ReLU()))
        channels = width
    return nn.Sequential(*layers, nn.Conv2d(channels, classes, 1))


def training_network(classes):
    """The network as it trains: batch norm after each hidden convolution, so it learns faster and further.
    `plain_weights` merges that back in: what is saved and run is `network`."""
    from torch import nn

    layers = []
    for i, layer in enumerate(network(classes)):
        layers.append(layer)
        if i % 2 == 0 and i < 2 * len(LAYERS):
            layers.append(nn.BatchNorm2d(layer.out_channels))
    return nn.Sequential(*layers)


def plain_weights(net):
    """{_shapes name: array} of `network` computing what `net` (plain or training, in eval mode) does."""
    from torch import nn

    convs = []
    for layer in net:
        if isinstance(layer, nn.Conv2d):
            convs.append((layer.weight.detach(), layer.bias.detach()))
        elif isinstance(layer, nn.BatchNorm2d):
            scale = layer.weight.detach() / (layer.running_var + layer.eps).sqrt()
            weight, bias = convs[-1]
            convs[-1] = (weight * scale[:, None, None, None],
                         (bias - layer.running_mean) * scale + layer.bias.detach())
    return {f"{2 * i}.{name}": value.cpu().numpy().copy()
            for i, pair in enumerate(convs) for name, value in zip(("weight", "bias"), pair)}


def _load_plain(net, weights, patches, device):
    """Put saved (plain) weights into a training network, to train on from them: each batch norm is set from the
    patches so that it changes nothing."""
    import torch
    from torch import nn

    convs = [layer for layer in net if isinstance(layer, nn.Conv2d)]
    norms = [layer for layer in net if isinstance(layer, nn.BatchNorm2d)]
    sums = [[0.0, 0.0, 0] for _ in norms]

    def watch(k):
        def hook(_layer, inputs, _output):
            x = inputs[0].double()
            sums[k][0] += x.sum((0, 2, 3))
            sums[k][1] += (x * x).sum((0, 2, 3))
            sums[k][2] += x.shape[0] * x.shape[2] * x.shape[3]
        return hook

    with torch.no_grad():
        for i, conv in enumerate(convs):
            conv.weight.copy_(torch.from_numpy(weights[f"{2 * i}.weight"]))
            conv.bias.copy_(torch.from_numpy(weights[f"{2 * i}.bias"]))
        net.eval()
        hooks = [layer.register_forward_hook(watch(k)) for k, layer in enumerate(norms)]
        rows = np.linspace(0, len(patches) - 1, min(len(patches), 2048)).astype(np.int64)
        for part in np.array_split(rows, (len(rows) + 255) // 256):
            net(_tensor(patches[part]).to(device))
        for hook in hooks:
            hook.remove()
        for layer, (total, squares, n) in zip(norms, sums):
            mean = total / n
            var = (squares / n - mean * mean).clamp_min(0)
            layer.running_mean.copy_(mean)
            layer.running_var.copy_(var)
            layer.weight.copy_((var.float() + layer.eps).sqrt())
            layer.bias.copy_(mean)


def _measure_norms(net, patches, often, rng, device):
    """Measure the batch-norm statistics afresh with the weights as they are now. The running ones trail behind
    them, and made the validation loss jump by an order of magnitude from one epoch to the next."""
    import torch
    from torch import nn

    norms = [layer for layer in net if isinstance(layer, nn.BatchNorm2d)]
    for layer in norms:
        layer.reset_running_stats()
        layer.momentum = None                        # the plain average of what follows
    rows = rng.choice(len(patches), 2048, p=often / often.sum())
    net.train()
    with torch.no_grad():
        for part in np.array_split(rows, 32):
            net(colour_jitter(_tensor(patches[part]).to(device), rng))
    for layer in norms:
        layer.momentum = 0.1


def slide_repeats(slides):
    """How many times an epoch sees each training cell (on average) so that every slide counts alike; 1 with one
    slide. `slides`: each cell's slide."""
    _, which, n = np.unique(slides, return_inverse=True, return_counts=True)
    q = len(slides) / (len(n) * n[which])
    q = np.minimum(q, q.min() * MAX_REPEAT)
    return q * (len(slides) / q.sum())


def _fair_share(sizes, limit):
    """How many to read of each slide's cells of a class: `limit` in all, a slide with few of them whole."""
    take, left = [0] * len(sizes), limit
    order = sorted(range(len(sizes)), key=sizes.__getitem__)
    for done, i in enumerate(order):
        take[i] = min(sizes[i], left // (len(order) - done))
        left -= take[i]
    return take


def _labelled_rows(cells):
    """Only cells explicitly labeled by a person are eligible."""
    from .cells import DELETED, EDITED

    rows = cells.data
    edited = (rows['flags'] & (EDITED | DELETED)) == EDITED
    rows = rows[edited & (rows['cls'] < len(cells.classes))]
    enabled = np.array([not removed for _, _, _, removed, _ in cells.classes], dtype=bool)
    return rows[enabled[rows['cls']]]


def label_counts(cells):
    return np.bincount(_labelled_rows(cells)["cls"], minlength=len(cells.classes))


def human_labels(cells):
    """Snapshot eligible centers and class names."""
    rows = _labelled_rows(cells)
    return np.column_stack((rows['x'], rows['y'])), [cells.classes[k][0] for k in rows['cls']]


def validate_head(head, classes):
    """Check a model file's weights without importing PyTorch."""
    shapes = _shapes(len(classes))
    from .cells import MAX_MODEL_CLASSES

    if not 2 <= len(classes) <= MAX_MODEL_CLASSES or shapes.keys() != head.keys() or any(
            head[k].shape != shape or head[k].dtype != np.float32 or not np.isfinite(head[k]).all()
            for k, shape in shapes.items()):
        raise ValueError("Invalid weights for a DIVA cell phenotyper")


def slide_reader(slide):
    """Return a model-grid reader and grid pixels per level-zero pixel."""
    import cv2
    from .features import read_rgb

    mpp = slide.mpp
    if mpp is None or not np.isfinite(mpp) or mpp <= 0:
        raise ValueError('Cell phenotyping needs a calibrated slide (µm/px).')
    step = MPP / mpp

    def read(x, y, w, h):
        x0, y0 = round(x * step), round(y * step)
        ww = max(1, round((x + w) * step) - x0)
        hh = max(1, round((y + h) * step) - y0)
        rgb = read_rgb(slide, x0, y0, ww, hh, MPP)
        if rgb.shape[:2] != (h, w):
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        return rgb

    return read, 1 / step


def point_tiles(read, xy, scale, cancel=lambda: False):
    """Yield RGB, input row indices and (x,y) feature-map indices for occupied tiles."""
    grid = np.rint(np.asarray(xy, dtype=np.float64).reshape(-1, 2) * scale / STRIDE).astype(np.int64)
    side = TILE // STRIDE
    boxes = grid // side
    order = np.lexsort((boxes[:, 0], boxes[:, 1]))
    sorted_boxes = boxes[order]
    breaks = np.flatnonzero(np.any(sorted_boxes[1:] != sorted_boxes[:-1], axis=1)) + 1
    for rows in np.split(order, breaks):
        if cancel():
            raise InterruptedError('Cell phenotyping canceled')
        if not len(rows):
            continue
        box = boxes[rows[0]]
        x, y = box * TILE - RADIUS
        size = TILE - STRIDE + PATCH
        yield read(int(x), int(y), size, size), rows, grid[rows] - box * side


def _tensor(rgb):
    import torch

    return torch.as_tensor(np.ascontiguousarray(rgb)).permute(0, 3, 1, 2).float().div_(255)


def _shapes(n_classes):
    """{weight name: shape} of the network for `n_classes` classes (PyTorch's state_dict names)."""
    shapes, channels = {}, 3
    for index, (width, kernel, _, _) in enumerate((*LAYERS, (n_classes, 1, 1, 1))):
        shapes[f"{2 * index}.weight"] = (width, channels, kernel, kernel)
        shapes[f"{2 * index}.bias"] = (width,)
        channels = width
    return shapes


def onnx_bytes(n_classes):
    """The network as an ONNX graph (no PyTorch needed): RGB 0-1 and the weights in, logits out. The weights are
    inputs, not constants, so one session serves every set of weights with this many classes (each Live Preview
    epoch, every saved model)."""
    from onnx import TensorProto, helper

    shapes = _shapes(n_classes)
    nodes, inputs, x = [], [helper.make_tensor_value_info("rgb", TensorProto.FLOAT, [1, 3, "h", "w"])], "rgb"
    for i, (_, kernel, stride, dilation) in enumerate((*LAYERS, (0, 1, 1, 1))):
        w, b = f"{2 * i}.weight", f"{2 * i}.bias"
        inputs += [helper.make_tensor_value_info(w, TensorProto.FLOAT, list(shapes[w])),
                   helper.make_tensor_value_info(b, TensorProto.FLOAT, list(shapes[b]))]
        nodes.append(helper.make_node("Conv", [x, w, b], [f"conv{i}"], kernel_shape=[kernel] * 2,
                                      strides=[stride] * 2, dilations=[dilation] * 2))
        x = f"conv{i}"
        if i < len(LAYERS):
            nodes.append(helper.make_node("Relu", [x], [f"relu{i}"]))
            x = f"relu{i}"
    graph = helper.make_graph(nodes, "diva-phenotype", inputs,
                              [helper.make_tensor_value_info(x, TensorProto.FLOAT, [1, n_classes, "fh", "fw"])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    return model.SerializeToString()


_sessions = {}
_sessions_lock = threading.Lock()


def session(n_classes):
    """(ONNX Runtime session, device) for `n_classes` classes, made once: DirectML on the GPU when it works, else
    the CPU."""
    with _sessions_lock:
        if n_classes not in _sessions:
            from . import resources
            ort = resources.onnxruntime()

            data = onnx_bytes(n_classes)
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            opts.intra_op_num_threads = resources.cpu_threads()
            made = None
            if "DmlExecutionProvider" in ort.get_available_providers():
                opts.enable_mem_pattern = False
                try:
                    with resources.GPU_LOCK:
                        made = ort.InferenceSession(data, opts, providers=[("DmlExecutionProvider",
                                                                            resources.dml_options())]), "GPU (DirectML)"
                except Exception as e:
                    made = None
                    resources.gpu_failed("The cell phenotyping model", e)
            if made is None:
                made = ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"]), "CPU"
            _sessions[n_classes] = made
        return _sessions[n_classes]


@dataclass
class Classifier:
    classes: tuple
    net: object = None         # the PyTorch network while training
    head: dict = None          # its weights as NumPy arrays, for running
    device: str = ""

    def weights(self):
        return plain_weights(self.net)

    @classmethod
    def from_weights(cls, classes, head):
        validate_head(head, classes)
        return cls(tuple(classes), head={k: np.ascontiguousarray(v, np.float32) for k, v in head.items()})

    def predict(self, read, xy, scale, cancel=lambda: False, progress=None):
        """Return one probability vector per input center, in input row order."""
        from . import resources

        if self.head is None:
            self.head = self.weights()
        with resources.timed("loading the model"):
            onnx, self.device = session(len(self.classes))
        out = np.empty((len(xy), len(self.classes)), dtype=np.float32)
        done = 0
        for rgb, rows, centres in point_tiles(read, xy, scale, cancel):
            x, y = centres.T
            feed = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255
            logits = resources.gpu_run(onnx, {"rgb": feed, **self.head})[0][0][:, y, x].T
            logits = logits - logits.max(axis=1, keepdims=True)
            p = np.exp(logits)
            out[rows] = p / p.sum(axis=1, keepdims=True)
            done += len(rows)
            if progress is not None:
                progress(done, len(xy))
        return out


def validation_split(sources, classes, share, mode, seed=0, cancel=lambda: False):
    """Keep whole slides or spatial blocks back. Guard against overlapping RGB crops."""
    if mode == "off":
        return sources, [], "Validation off"

    from scipy.spatial import cKDTree

    encoded, next_group = [], 0
    name_to_index = {name: i for i, name in enumerate(classes)}
    for _read, xy, scale, labels in sources:
        centres = np.rint(xy * (scale / STRIDE)) * STRIDE
        block = (np.zeros(len(xy), np.int64) if mode == "slides" else
                 np.unique((centres // 256).astype(np.int64), axis=0, return_inverse=True)[1])
        block += next_group
        if len(block):
            next_group = int(block.max()) + 1
        encoded.append((centres, block, np.array([name_to_index[label] for label in labels], dtype=np.int64)))
    if next_group < 2:
        return sources, [], "No separate labeled slides" if mode == "slides" else "Too few labeled areas"
    groups = np.concatenate([b for _, b, _ in encoded])
    labels = np.concatenate([y for _, _, y in encoded])
    counts = np.zeros((next_group, len(classes)), dtype=np.int64)
    np.add.at(counts, (groups, labels), 1)
    total = counts.sum(axis=0)
    rng = np.random.default_rng(seed)
    size = min(next_group - 1, max(1, round(next_group * share)))
    candidates = []
    for _ in range(min(96, max(24, next_group * 4))):
        ids = rng.choice(next_group, size, replace=False)
        n = counts[ids].sum(axis=0)
        if n.any() and np.all(total - n >= 2):
            candidates.append((int((n > 0).sum()), abs(n.sum() - total.sum() * share), ids))
    for _, _, ids in sorted(candidates, key=lambda c: (-c[0], c[1])):
        if cancel():
            raise InterruptedError
        tr, va = [], []
        for (read, xy, scale, names), (centres, block, _) in zip(sources, encoded):
            held = np.isin(block, ids)
            train = ~held
            if mode != "slides" and held.any():
                # Two stride-aligned crops of width PATCH can share pixels at this distance.
                near = cKDTree(centres[held]).query_ball_point(centres[train], 2 * RADIUS,
                                                            p=np.inf, return_length=True)
                train[train] = near == 0
            names = np.asarray(names)
            if train.any():
                tr.append((read, xy[train], scale, names[train].tolist()))
            if held.any():
                va.append((read, xy[held], scale, names[held].tolist()))
        remaining = {name: 0 for name in classes}
        for _, _, _, names in tr:
            for name in names:
                remaining[name] += 1
        if min(remaining.values()) >= 2:
            return tr, va, "whole slides" if mode == "slides" else "held-out areas"
    return sources, [], "Too few separated labels for validation"


def _samples(sources, classes, limit, rng, cancel, minimum):
    selected = [[] for _ in sources]
    counts = np.zeros(len(classes), np.int64)
    indexed = {name: [] for name in classes}
    for i, (_, _, _, labels) in enumerate(sources):
        for j, label in enumerate(labels):
            if label in indexed:
                indexed[label].append((i, j))
    for k, label in enumerate(classes):
        refs = indexed[label]
        if len(refs) < minimum:
            raise ValueError(f"Label at least {minimum} examples of {label!r}.")
        by_slide = {}
        for i, j in refs:
            by_slide.setdefault(i, []).append(j)
        for (i, rows), n in zip(by_slide.items(), _fair_share([len(r) for r in by_slide.values()], limit)):
            selected[i] += [(rows[idx], k) for idx in rng.choice(len(rows), n, replace=False)]
            counts[k] += n
    patches = np.empty((sum(counts), PATCH, PATCH, 3), dtype=np.uint8)
    labels = np.empty(sum(counts), dtype=np.int64)
    slides = np.empty(sum(counts), dtype=np.int64)
    start = 0
    for slide, ((read, xy, scale, _), subset) in enumerate(zip(sources, selected)):
        if not subset:
            continue
        indices, targets = np.asarray(subset).T
        end = start + len(indices)
        labels[start:end] = targets
        slides[start:end] = slide
        for rgb, rows, centres in point_tiles(read, np.asarray(xy)[indices], scale, cancel):
            for row, (x, y) in zip(rows, centres * STRIDE):
                patches[start + row] = rgb[y:y + PATCH, x:x + PATCH]
        start = end
    return patches, labels, counts, slides


def _evaluate(net, patches, labels, nc, cancel, device):
    import torch
    from torch.nn import functional as F

    if not len(labels):
        return None, {}
    hits = np.zeros(nc, dtype=np.int64)
    losses = 0.0
    net.eval()
    with torch.inference_mode():
        for rows in np.array_split(np.arange(len(labels)), (len(labels) + 31) // 32):
            if cancel():
                raise InterruptedError
            target = labels[rows]
            logits = net(_tensor(patches[rows]).to(device))[:, :, 0, 0]
            correct = logits.argmax(dim=1).cpu().numpy() == target
            hits += np.bincount(target[correct], minlength=nc)
            losses += float(F.cross_entropy(logits, torch.from_numpy(target).to(device), reduction="sum"))
    counts = np.bincount(labels, minlength=nc)
    return losses / len(labels), {
        "accuracy": float(hits.sum() / len(labels)),
        "recall": [float(n / d) if d else None for n, d in zip(hits, counts)],
        "validation_cells": int(len(labels)),
    }


def per_class_limit(n_classes):
    """How many labeled cells of each class one training run reads."""
    return max(1000, MAX_CROPS // max(1, n_classes))


def prepare_samples(sources, validation=(), *, classes=None, max_per_class=None, seed=0, cancel=lambda: False):
    """Read a bounded sample of the labeled RGB crops in the slide-reading process."""
    sources = list(sources)
    if any(len(xy) != len(labels) for _, xy, _, labels in sources):
        raise ValueError('Every training center must have exactly one label.')
    classes = (tuple(classes) if classes is not None else
               tuple(sorted({label for _, _, _, labels in sources for label in labels})))
    if len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError('Label at least two cell classes before training.')
    if max_per_class is None:
        max_per_class = per_class_limit(len(classes))
    if max_per_class < 2:
        raise ValueError('Need room for at least two examples per class.')
    rng = np.random.default_rng(seed)
    patches, labels, counts, slides = _samples(sources, classes, max_per_class, rng, cancel, 2)
    val_patches, val_labels = _samples(validation, classes, max_per_class, rng, cancel, 0)[:2]
    return classes, patches, labels, counts, val_patches, val_labels, slides


def fit(sources, *, epochs=12, max_per_class=None, seed=0, cancel=lambda: False,
        classes=None, initial=None, on_epoch=None, validation=(), on_training=None):
    """Train from slide readers in the calling process."""
    samples = prepare_samples(sources, validation, classes=classes, seed=seed,
                              max_per_class=max_per_class, cancel=cancel)
    if on_training is not None:
        on_training()
    return fit_samples(*samples, epochs=epochs, seed=seed, cancel=cancel, initial=initial, on_epoch=on_epoch)


def colour_jitter(x, rng):
    """Vary each crop's color as stains and scanners do: optical density per channel scaled and shifted a little.
    `x`: float tensor (N, 3, H, W), RGB 0-1."""
    import torch

    n = x.shape[0]
    scale = torch.as_tensor(1 + rng.uniform(-JITTER_SCALE, JITTER_SCALE, (n, 3, 1, 1)), dtype=x.dtype,
                            device=x.device)
    shift = torch.as_tensor(rng.uniform(-JITTER_SHIFT, JITTER_SHIFT, (n, 3, 1, 1)), dtype=x.dtype, device=x.device)
    od = -torch.log(x.clamp(1 / 255, 1))
    return torch.exp(-(od * scale + shift).clamp_min(0))


def fit_samples(classes, patches, labels, counts, val_patches, val_labels, slides=None, *, device="cpu",
                epochs=None, seed=0, cancel=lambda: False, initial=None, on_epoch=None):
    """Train and validate on the selected device. Portable weights are returned on the CPU. With `epochs` None it
    trains until `on_epoch` asks it to stop ("why": "limit" in the last epoch's metrics when it reached MAX_STEPS). When
    the loss stops improving the learning rate drops once (it often improves again). Each epoch's metrics say
    "improving" or "not improving"; the caller keeps the best one."""
    import torch
    from torch.nn import functional as F

    if epochs is not None and epochs < 1:
        raise ValueError("Need at least one epoch.")
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = training_network(len(classes))
    net.to(device)
    if initial is not None:
        _load_plain(net, initial, patches, device)
    often = np.ones(len(labels)) if slides is None else slide_repeats(slides)
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    seen = np.bincount(labels, weights=often, minlength=len(classes))         # cells of each class per epoch
    weights = torch.as_tensor(np.sqrt(seen.max() / seen), dtype=torch.float32, device=device)
    per_epoch = (len(labels) + 31) // 32
    patience = max(MIN_PATIENCE, -(-PATIENCE_STEPS // per_epoch))
    best, since, lowered, steps = None, 0, False, 0
    for epoch in count() if epochs is None else range(epochs):
        net.train()
        total_loss = torch.zeros((), device=device)
        batches = 0
        times = often.astype(np.int64) + (rng.random(len(often)) < often % 1)
        order = rng.permutation(np.repeat(np.arange(len(labels)), times))
        for rows in np.array_split(order, (len(order) + 31) // 32):
            if cancel():
                raise InterruptedError('Cell phenotyping canceled')
            rgb = np.rot90(patches[rows], int(rng.integers(4)), axes=(1, 2))
            if rng.integers(2):
                rgb = rgb[:, :, ::-1]
            logits = net(colour_jitter(_tensor(rgb).to(device), rng))[:, :, 0, 0]
            loss = F.cross_entropy(logits, torch.from_numpy(labels[rows]).to(device), weight=weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.detach()
            batches += 1
        steps += batches
        _measure_norms(net, patches, often, rng, device)
        if on_epoch is None:
            continue
        train_loss = float(total_loss / batches)
        val_loss, metrics = _evaluate(net, val_patches, val_labels, len(classes), cancel, device)
        key = val_loss if val_loss is not None and np.isfinite(val_loss) else train_loss
        if best is None or key < best - max(LEVEL_REL * best, LEVEL_ABS):
            best, since, lowered = key, 0, False
        else:
            best, since = min(best, key), since + 1
            if since >= patience and not lowered:
                for group in optimizer.param_groups:
                    group["lr"] *= 0.3
                lowered = True
        metrics = dict(metrics, state="improving" if since < 2 else "not improving")
        why = "limit" if epochs is None and steps >= MAX_STEPS else None
        if why:
            metrics["why"] = why
        if on_epoch(epoch + 1, epochs, train_loss, val_loss, metrics, Classifier(classes, net)) or why:
            break
    return Classifier(classes, net.cpu().eval())
