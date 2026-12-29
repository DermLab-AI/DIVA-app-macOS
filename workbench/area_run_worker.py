"""Isolate native Windows area-model inference from the desktop process: runs one job after another, each a line of JSON
on stdin, until nothing comes for a while or DIVA is gone (area_helper starts it)."""
import faulthandler
import gc
import json
import os
import queue
import sys
import threading
import traceback
from pathlib import Path

import numpy as np

from . import resources, sessionlog, tissue_model
from .slides import RealSlide


def send(**data):
    print(json.dumps(data), flush=True)


def one(folder, slide, region, id=None):
    """Run the model in `folder` on a slide (or a region of it): its class map goes to cells.npy there."""
    resources.steps_begin()
    work = Path(folder)
    with resources.timed("opening the slide"):
        slide = RealSlide(slide)
        slide.open()
    if slide.error:
        raise RuntimeError(slide.error)
    with resources.timed("loading the model"):
        model = tissue_model.read_model(work / "model.npz")
        _session, device = tissue_model.encoder()
        if model.get("kind") == "deep":
            tissue_model.decoder_session(model)
    send(device=device)
    classify = tissue_model.classify_deep if model.get("kind") == "deep" else tissue_model.classify
    raw, px = classify(slide, model, progress=lambda frac: send(progress=frac), region=region)
    with resources.timed("handing over the result"):
        np.save(work / "cells.npy", raw, allow_pickle=False)
    send(px=px, steps=resources.steps_end(), left=resources.steps_left(), done=True)


def main(idle):
    faulthandler.enable()
    sessionlog.log = lambda kind, text: send(log=[kind, text])       # (DIVA writes the session log)
    sessionlog.system_trouble = lambda *a: None
    jobs = queue.Queue()

    def listen():
        for line in sys.stdin:
            jobs.put(line)
        os._exit(0)                                                 # DIVA closed it, or is gone
    threading.Thread(target=listen, name="stdin", daemon=True).start()
    send(ready=True)
    while True:
        try:
            line = jobs.get(timeout=idle)
        except queue.Empty:
            os._exit(0)
        try:
            one(**json.loads(line))
        except Exception as e:
            send(error=str(e) or type(e).__name__, trace=traceback.format_exc()[-6000:])
        gc.collect()                                                # (lets go of the slide's file)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 300.0)
