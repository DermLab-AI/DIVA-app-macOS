"""Train a tissue classifier's deep decoder (a small U-Net-style network on the frozen encoder's feature maps plus
the image itself), then export it to ONNX. Runs as its own process, in the training environment (.venv-train:
PyTorch with CUDA or Apple Metal; without a usable GPU it exits with code 4 and says so: no training on the processor). Only PyTorch, NumPy and
ONNX are needed; nothing else of DIVA is imported.

    python deep_train.py <folder> <decoder.onnx> <max steps> [<check crops> [<weights.pt>]]

Started as soon as training starts, so loading PyTorch and the graphics card happens while DIVA reads; it trains on
the crops as they arrive and keeps taking more:
- folder/chunk_00001.npz, chunk_00002.npz, …: crops, written by DIVA as it reads them: f4 (n, 24, C/4, C/4), f8
  (n, 32, C/8, C/8), f16 (n, 48, C/16, C/16) float16 encoder feature maps; rgb (n, 3, C, C) uint8; lab (n, C, C)
  uint8 class per model pixel (255: not labeled); val (n,) bool: kept back to check on; ids (n,) int64: a crop with
  an id seen before replaces it (its labels changed; one with no labels left drops out); n_classes.
- flag files in the folder: inputs_done (the planned sample is all there), preview (save snapshots for the Live
  Preview), finish (stop now).
Each batch is drawn evenly from every training crop there so far, so the first ones don't dominate. It trains until
DIVA says finish (the person decides, watching the curve). Every report is scored on the check crops (the first
<check crops> kept-back crops, which DIVA sends first, so every report is scored on the same ones); once the input is
done, when the validation loss hasn't improved by LEVEL_REL for half of PATIENCE steps the learning rate drops, and the
reports say "not improving". <max steps> is the most it trains.
<weights.pt> (Continue training): it starts from those weights with AdamW's state and the learning rate as they were
(weights saved alone, from before: at half the learning rate), and they are the best so far until it beats them (so
continuing never leaves it worse). The kept weights, with the optimizer's state at them, are saved as
<decoder.onnx>.pt.

Prints JSON lines: {"device"}; {"step", "of", "train", "val", "acc", "crops", "state"} about every REPORT_S s
(training loss, validation loss and pixel accuracy on the check crops; "improving" or "not improving"); {"snapshot": path}
about every SNAP_S s while preview is set (the network so far, as ONNX); {"done", "metrics", "params", "why"} ("why":
"levelled", "limit" (max steps) or "finish"). The weights with the lowest validation
loss after the input is done are kept; the export takes f4, f8, f16 and x (RGB in 0..1, any size that is a multiple
of 16) and gives "logits" (1, classes, H, W) at the image's own resolution."""
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NO_CUDA = ("Training needs Apple Metal (MPS)" if sys.platform == "darwin" else "Training needs an NVIDIA GPU with CUDA")
BS = 8
LR = 1e-3
REPORT_S = float(os.environ.get("DIVA_DEEP_REPORT_S", 1.0))     # (tests set them shorter)
SNAP_S = float(os.environ.get("DIVA_DEEP_SNAP_S", 3.0))
MIN_START = 4                 # training crops before the first step (fewer if the input is done)
VAL_MAX = 64                  # kept-back crops checked on at each report (the first ones; all of them at the end)
LEVEL_REL = 0.01              # a validation loss this much (relative) under the best so far counts as improving
LEVEL_ABS = 5e-4              # ... and this much at least (tiny losses wobble by more than 1 % from noise alone)
PATIENCE = int(os.environ.get("DIVA_DEEP_PATIENCE", 0)) or None   # steps without improving before it stops (default:
                                                                    # 3 passes over the training crops, 40 at least,
                                                                    # a third of the most it trains at most)


def say(**kw):
    print(json.dumps(kw), flush=True)


class Decoder(nn.Module):
    """Coarse to fine: the 1/16 map, enlarged and added to the 1/8 map, then to the 1/4 map (each through a 1 x 1
    projection, then a 3 x 3 convolution), enlarged to full resolution and joined with a small convolution of the
    image's own pixels (sharp edges), then two convolutions to the classes. About 30,000 weights."""

    def __init__(self, n_classes, mean, std, w=32):
        super().__init__()
        self.register_buffer("m4", torch.tensor(mean[0]).view(1, -1, 1, 1))
        self.register_buffer("s4", torch.tensor(std[0]).view(1, -1, 1, 1))
        self.register_buffer("m8", torch.tensor(mean[1]).view(1, -1, 1, 1))
        self.register_buffer("s8", torch.tensor(std[1]).view(1, -1, 1, 1))
        self.register_buffer("m16", torch.tensor(mean[2]).view(1, -1, 1, 1))
        self.register_buffer("s16", torch.tensor(std[2]).view(1, -1, 1, 1))
        self.p16, self.p8, self.p4 = nn.Conv2d(48, w, 1), nn.Conv2d(32, w, 1), nn.Conv2d(24, w, 1)
        self.c8 = nn.Sequential(nn.Conv2d(w, w, 3, padding=1), nn.ReLU())
        self.c4 = nn.Sequential(nn.Conv2d(w, w, 3, padding=1), nn.ReLU())
        self.img = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 16, 3, padding=1), nn.ReLU())
        self.out = nn.Sequential(nn.Conv2d(w + 16, 24, 3, padding=1), nn.ReLU(), nn.Conv2d(24, n_classes, 1))

    def forward(self, f4, f8, f16, x):
        f4, f8, f16 = (f4 - self.m4) / self.s4, (f8 - self.m8) / self.s8, (f16 - self.m16) / self.s16
        p = self.p16(f16)
        p = F.interpolate(p, scale_factor=2.0, mode="nearest") + self.p8(f8)
        p = self.c8(p)
        p = F.interpolate(p, scale_factor=2.0, mode="nearest") + self.p4(f4)
        p = self.c4(p)
        p = F.interpolate(p, scale_factor=4.0, mode="bilinear", align_corners=False)
        return self.out(torch.cat([p, self.img(x)], 1))


def augment(batch, rng):
    """The same random flip / quarter turn for every map of a batch (tissue has no up or left)."""
    k = int(rng.integers(4))
    flip = bool(rng.integers(2))
    out = []
    for t in batch:
        t = torch.rot90(t, k, dims=(-2, -1))
        out.append(torch.flip(t, dims=(-1,)) if flip else t)
    return out


class Crops:
    """The crops so far (as they came: float16 maps, uint8 pixels and labels), by id."""

    def __init__(self):
        self.f4, self.f8, self.f16, self.rgb, self.lab, self.val, self.ids = [], [], [], [], [], [], []
        self.index = {}
        self.nc = None
        self.seen = set()

    def poll(self, folder):
        """Read new chunk files; True when anything changed."""
        new = sorted(n for n in os.listdir(folder) if n.startswith("chunk_") and n.endswith(".npz")
                     and n not in self.seen)
        for name in new:
            self.seen.add(name)
            with np.load(os.path.join(folder, name)) as z:
                self.nc = int(z["n_classes"])
                for i in range(len(z["ids"])):
                    cid = int(z["ids"][i])
                    row = (z["f4"][i], z["f8"][i], z["f16"][i], z["rgb"][i], z["lab"][i], bool(z["val"][i]))
                    j = self.index.get(cid)
                    if j is None:
                        self.index[cid] = j = len(self.ids)
                        for lst, v in zip((self.f4, self.f8, self.f16, self.rgb, self.lab, self.val), row):
                            lst.append(v)
                        self.ids.append(cid)
                    else:
                        for lst, v in zip((self.f4, self.f8, self.f16, self.rgb, self.lab, self.val), row):
                            lst[j] = v
        return bool(new)

    def train_idx(self):
        return [i for i in range(len(self.ids)) if not self.val[i] and (self.lab[i] != 255).any()]

    def val_idx(self, most=None):
        v = [i for i in range(len(self.ids)) if self.val[i] and (self.lab[i] != 255).any()]
        return v[:most] if most else v

    def batch(self, idx, dev):
        f4 = torch.from_numpy(np.stack([self.f4[i] for i in idx]).astype(np.float32))
        f8 = torch.from_numpy(np.stack([self.f8[i] for i in idx]).astype(np.float32))
        f16 = torch.from_numpy(np.stack([self.f16[i] for i in idx]).astype(np.float32))
        rgb = torch.from_numpy(np.stack([self.rgb[i] for i in idx]).astype(np.float32) / 255.0)
        lab = torch.from_numpy(np.stack([self.lab[i] for i in idx]).astype(np.int64))
        return f4, f8, f16, rgb, lab


def export(net, path, C):
    """The network as ONNX at `path` (written beside it, then moved into place)."""
    m = copy.deepcopy(net).cpu().eval()
    dummy = (torch.zeros(1, 24, C // 4, C // 4), torch.zeros(1, 32, C // 8, C // 8), torch.zeros(1, 48, C // 16, C // 16),
             torch.zeros(1, 3, C, C))
    tmp = path + ".part"
    torch.onnx.export(m, dummy, tmp, input_names=["f4", "f8", "f16", "x"], output_names=["logits"],
                      dynamic_axes={"f4": {2: "h4", 3: "w4"}, "f8": {2: "h8", 3: "w8"}, "f16": {2: "h16", 3: "w16"},
                                    "x": {2: "h", 3: "w"}, "logits": {2: "h", 3: "w"}},
                      opset_version=17, dynamo=False)
    os.replace(tmp, path)


def main():
    folder, dst = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    n_check = int(sys.argv[4]) if len(sys.argv) > 4 and int(sys.argv[4]) > 0 else VAL_MAX
    init = sys.argv[5] if len(sys.argv) > 5 else None
    flag = lambda name: os.path.exists(os.path.join(folder, name))
    # Verify the training device before waiting for the first crops.
    try:
        backend = "mps" if sys.platform == "darwin" else "cuda"
        if not (torch.backends.mps.is_available() if backend == "mps" else torch.cuda.is_available()):
            raise RuntimeError(f"no {backend} device")
        dev = torch.device(backend)
        (torch.ones(8, device=dev) * 2).sum().item()
    except Exception as e:
        print(f"GPU check failed: {e}", file=sys.stderr)
        print(NO_CUDA, file=sys.stderr)
        sys.exit(4)
    name = "Apple Metal, MPS" if dev.type == "mps" else f"{torch.cuda.get_device_name(dev)}, CUDA"
    say(device=f"GPU ({name})")
    data = Crops()
    while True:                                       # the first crops
        data.poll(folder)
        tr = data.train_idx()
        done = flag("inputs_done")
        if len(tr) >= MIN_START or (done and tr):
            break
        if (done or flag("finish")) and not tr:
            print("no labeled training crops", file=sys.stderr)
            sys.exit(3)
        time.sleep(0.05)
    nc = data.nc
    f4, f8, f16, _rgb, _lab = data.batch(tr[:64], "cpu")
    mean = [t.mean((0, 2, 3)).numpy() for t in (f4, f8, f16)]
    std = [t.std((0, 2, 3)).numpy() + 1e-5 for t in (f4, f8, f16)]
    net = Decoder(nc, mean, std).to(dev)
    init_state, init_opt, init_lr = None, None, None
    if init:                                          # Continue training: from these weights (and optimizer)
        saved = torch.load(init, map_location=dev)
        if isinstance(saved, dict) and "model" in saved:
            init_state, init_opt, init_lr = saved["model"], saved.get("opt"), saved.get("lr_k")
        else:                                         # (saved before the optimizer was: weights alone)
            init_state = saved
        net.load_state_dict(init_state)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    if init_opt is not None:                          # AdamW's moments as they were: it carries on, same momentum
        opt.load_state_dict(init_opt)
    rng = np.random.default_rng(0)
    C = data.rgb[0].shape[-1]

    def weights():
        labs = np.concatenate([data.lab[i][data.lab[i] != 255].ravel() for i in data.train_idx()] or
                              [np.zeros(0, np.uint8)])
        counts = np.bincount(labs, minlength=nc).astype(np.float64)
        w = np.where(counts > 0, counts.sum() / (nc * np.maximum(counts, 1)), 0.0)
        return nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32).to(dev), ignore_index=255)

    crit = weights()

    def check(idx):
        """(loss, pixel accuracy) on crops `idx` (None, None without any)."""
        if not idx:
            return None, None
        net.eval()
        tot, n, right, px = 0.0, 0, 0, 0
        with torch.no_grad():
            for a in range(0, len(idx), BS):
                j = idx[a:a + BS]
                f4, f8, f16, rgb, y = (t.to(dev) for t in data.batch(j, dev))
                out = net(f4, f8, f16, rgb)
                m = y != 255
                if m.any():
                    tot += float(crit(out, y)) * len(j)
                    n += len(j)
                    right += int((out.argmax(1)[m] == y[m]).sum())
                    px += int(m.sum())
        net.train()
        return (tot / n if n else None), (right / px if px else None)

    step, done_at, window = 0, None, []
    best, best_state, best_step, lowered, why = None, None, 0, False, "limit"
    lr_k = float(init_lr) if init_lr is not None else (0.5 if init else 1.0)   # (weights alone: a gentler start)
    best_opt, best_lr = (copy.deepcopy(init_opt), lr_k) if init_opt is not None else (None, lr_k)
    last_report, last_snap = time.perf_counter(), time.perf_counter()
    snaps = []
    kept = "last"                                     # the weights kept: "last", "best" or "start" (continuing)
    net.train()
    while True:
        if step % 5 == 0 and data.poll(folder):
            crit = weights()
            tr = data.train_idx()
        if done_at is None and flag("inputs_done"):
            data.poll(folder)
            tr = data.train_idx()
            crit = weights()
            done_at = best_step = step
            if init_state is not None:                # the weights it started from: the best until beaten
                cur = {k: v.detach().clone() for k, v in net.state_dict().items()}
                net.load_state_dict(init_state)
                best, _a = check(data.val_idx(n_check))
                best_state = {k: v.detach().clone() for k, v in init_state.items()} if best is not None else None
                kept = "start" if best is not None else "last"
                net.load_state_dict(cur)
        total = steps
        patience = PATIENCE or max(20, min(max(40, 3 * math.ceil(len(tr) / BS)), total // 3))
        since = step - best_step if done_at is not None else 0
        if flag("finish"):
            why = "finish"
            break
        if done_at is not None and step >= total:
            why = "limit"
            break
        if done_at is not None and since >= patience // 2 and not lowered:
            lr_k, lowered = lr_k * 0.3, True          # stalling: smaller steps first (it often improves again)
        for g in opt.param_groups:
            g["lr"] = LR * lr_k
        if not tr:                                    # every training crop's labels were removed: wait for more
            time.sleep(0.1)
            data.poll(folder) and (tr := data.train_idx())
            continue
        j = rng.choice(tr, BS, replace=len(tr) < BS)
        ins = augment(list(data.batch(list(j), dev)), rng)
        ins = [t.to(dev) for t in ins]
        y = ins.pop()
        if (y != 255).any():
            loss = crit(net(*ins), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            window.append(float(loss))
        step += 1
        now = time.perf_counter()
        if now - last_report >= REPORT_S and window:
            vl, acc = check(data.val_idx(n_check))
            tl = float(np.mean(window))
            window = []
            key = vl if vl is not None else tl
            saved = done_at is not None and (best is None or key < best)      # (these weights are kept: the best yet)
            kept = "best" if saved else kept
            if done_at is not None and (best is None or key < best - max(LEVEL_REL * best, LEVEL_ABS)):
                best, best_step, lowered = key, step, False
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                best_opt, best_lr = copy.deepcopy(opt.state_dict()), lr_k
            elif done_at is not None and best_state is not None and key < best:
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}   # (a little better: kept)
                best_opt, best_lr = copy.deepcopy(opt.state_dict()), lr_k
                best = key
            state = "improving" if done_at is None or step - best_step < max(1, patience // 3) else "not improving"
            say(step=step, of=total, train=tl, val=vl, acc=acc, crops=len(data.ids), state=state,
                lr=LR * lr_k, saved=saved)
            last_report = time.perf_counter()
        if flag("preview") and now - last_snap >= SNAP_S:
            path = os.path.join(folder, f"snap_{step:07d}.onnx")
            export(net, path, C)
            say(snapshot=path)
            snaps.append(path)
            for old in snaps[:-3]:                    # DIVA reads each as it hears of it
                try:
                    os.remove(old)
                except OSError:
                    pass
            snaps = snaps[-3:]
            last_snap = time.perf_counter()

    if best_state is not None:
        net.load_state_dict(best_state)
    kept_loss = check(data.val_idx(n_check))[0]
    net.eval()
    metrics = {}
    va = data.val_idx()
    if va:                                            # scores of the kept weights: accuracy, per-class recall
        conf = np.zeros((nc, nc), np.int64)
        with torch.no_grad():
            for a in range(0, len(va), BS):
                j = va[a:a + BS]
                f4, f8, f16, rgb, y = data.batch(j, dev)
                pred = net(f4.to(dev), f8.to(dev), f16.to(dev), rgb.to(dev)).argmax(1).cpu().numpy()
                y = y.numpy()
                m = y != 255
                np.add.at(conf, (y[m], pred[m]), 1)
        rows = conf.sum(1)
        metrics = {"accuracy": float(np.trace(conf) / max(conf.sum(), 1)),
                   "recall": [float(conf[k, k] / rows[k]) if rows[k] else None for k in range(nc)]}
    export(net, dst, C)
    # to continue from: the kept weights with the optimizer's state and learning rate as they were at them
    torch.save({"model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                "opt": best_opt if best_opt is not None else opt.state_dict(), "lr_k": best_lr}, dst + ".pt")
    say(done=True, metrics=metrics, params=int(sum(p.numel() for p in net.parameters())), steps=step, lr=LR * lr_k, kept=kept, val=kept_loss,
        crops={"train": len(data.train_idx()), "val": len(va)}, why=why)


if __name__ == "__main__":
    main()
