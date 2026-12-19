"""Perception. A detector finds objects in the head camera's colour picture (boxes with words and scores);
the depth picture and the camera's estimated pose turn each box into an object in the map: where it stands, its
footprint, height, colour and the direction of its long side. Detectors are pluggable:
  'owl' etc.  a pretrained open-vocabulary detector (asked for objects by name), run in its own process;
  'seg'       a stand-in built from the simulator's object labels, with misses and jitter: scaffolding for
              development only, never used for a measured result.
The robot never receives the simulator's labels or positions from a real detector backend."""
import math
import multiprocessing as mp
import os
import time

import numpy as np


def no_throttle():
    """Ask Windows not to slow this process down (EcoQoS power throttling: low clocks or the efficiency cores, which
    it applies by its own rules, e.g. to processes of an app that is not in front). True if it took; a no-op
    elsewhere."""
    if os.name != "nt":
        return False
    import ctypes
    import ctypes.wintypes as wt

    class State(ctypes.Structure):
        _fields_ = [("Version", wt.ULONG), ("ControlMask", wt.ULONG), ("StateMask", wt.ULONG)]
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = wt.HANDLE
    k.SetProcessInformation.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
    s = State(1, 0x1 | 0x4, 0x0)          # execution speed and timer resolution: decided by us, not throttled
    return bool(k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s)))

COLOURS = {"orange": (0.95, 0.48, 0.08), "red": (0.80, 0.12, 0.10), "yellow": (0.92, 0.82, 0.15),
           "green": (0.25, 0.55, 0.25), "blue": (0.20, 0.38, 0.85), "brown": (0.55, 0.38, 0.24),
           "grey": (0.55, 0.55, 0.55), "white": (0.92, 0.92, 0.90), "black": (0.12, 0.12, 0.13)}


def colour_name(rgb01):
    """Nearest named colour by hue and lightness (the picture's light changes brightness more than hue)."""
    import colorsys
    h, l, s = colorsys.rgb_to_hls(*np.clip(rgb01, 0, 1))
    best, bd = None, 1e9
    for nm, c in COLOURS.items():
        h2, l2, s2 = colorsys.rgb_to_hls(*c)
        if s < 0.18 or s2 < 0.18:                 # greys: compare lightness only
            dist = abs(l - l2) * 2 + (0.0 if (s < 0.18) == (s2 < 0.18) else 1.0)
        else:
            dh = min(abs(h - h2), 1 - abs(h - h2))
            dist = dh * 4 + abs(l - l2) + abs(s - s2) * 0.5
        if dist < bd:
            best, bd = nm, dist
    return best


def localize(box, depth, rgb, f, cx, cy, cam_pos, cam_R, floor_z=0.03, area_weighted=True, trim=0.15,
             extent_mid=False):
    """One detection box -> an object in the map frame, from the depth pixels inside it. Returns None when the box
    holds too little depth. cam_R maps camera axes (x right, y up, looking along -z) into the map frame."""
    H, W = depth.shape
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    xs0, xs1 = int(max(0, x0 + trim * bw)), int(min(W, x1 - trim * bw))
    ys0, ys1 = int(max(0, y0 + 0.15 * bh)), int(min(H, y1 - 0.15 * bh))
    if xs1 - xs0 < 2 or ys1 - ys0 < 2:
        return None
    dep = depth[ys0:ys1, xs0:xs1]
    v, u = np.mgrid[ys0:ys1, xs0:xs1]
    ok = dep > 0.05
    if ok.sum() < 12:
        return None
    d, u, v = dep[ok], u[ok] + 0.5, v[ok] + 0.5
    pc = np.stack([(u - cx) / f * d, -(v - cy) / f * d, -d], 1)
    pm = pc @ cam_R.T + cam_pos
    keep = pm[:, 2] > floor_z
    if keep.sum() < 12:
        return None
    pm, d = pm[keep], d[keep]
    col = rgb[ys0:ys1, xs0:xs1][ok][keep].astype(float) / 255.0
    # the nearest solid surface in the box: the closest depth band holding a fifth of the pixels
    order = np.sort(d)
    near = order[int(0.05 * len(order))]
    band = d < near + 0.45
    if band.sum() < 8:
        band = d < near + 0.9
    pm, col = pm[band], col[band]
    xy = pm[:, :2]
    if area_weighted:
        # each pixel covers surface area in proportion to its depth squared: a plain mean over pixels leans toward
        # the near end of anything seen at an angle
        wgt = d[band] ** 2
        c = (xy * wgt[:, None]).sum(0) / wgt.sum()
    else:
        c = xy.mean(0)
    if extent_mid and len(xy) > 8:
        # the middle of its extent along its long side (robust ends), the mean across it
        c0 = xy.mean(0)
        ev_, evec_ = np.linalg.eigh(np.cov((xy - c0).T))
        u = evec_[:, 1]
        pr = (xy - c0) @ u
        lo, hi = np.percentile(pr, [3, 97])
        c = c0 + u * (0.5 * (lo + hi)) + (c - c0) - u * float(np.dot(c - c0, u))
    if len(xy) > 4:
        cov = np.cov((xy - c).T)
        ev, evec = np.linalg.eigh(cov)
        major = evec[:, 1]
        proj = (xy - c) @ evec
        ext = proj.max(0) - proj.min(0)
        ang = math.atan2(major[1], major[0])
    else:
        ext, ang = np.zeros(2), 0.0
    return {"xy": c, "size": [float(ext[1]), float(ext[0])], "z": [float(pm[:, 2].min()), float(pm[:, 2].max())],
            "yaw": ang, "colour": colour_name(np.median(col, 0)), "range": float(np.median(d[band])),
            "n_px": int(band.sum())}


# ---------------------------------------------------------------- detector backends
HF = {"owlvit": "google/owlvit-base-patch32", "owlv2": "google/owlv2-base-patch16-ensemble",
      "gdino": "IDEA-Research/grounding-dino-tiny"}


class Owl2:
    """OWLv2 (base, patch 16) on a padded square picture at `size` pixels a side, position embeddings interpolated
    when size is not the model's 960: 640 runs about 3x faster on CPU for a small loss on far objects."""
    def __init__(self, prompts, size=640):
        import torch
        from transformers import AutoProcessor, Owlv2ForObjectDetection
        repo = HF["owlv2"]
        self.torch, self.size, self.prompts = torch, size, dict(prompts)
        self.proc = AutoProcessor.from_pretrained(repo)
        self.model = Owlv2ForObjectDetection.from_pretrained(repo, use_safetensors=True).eval()
        self.mean = np.asarray(self.proc.image_processor.image_mean, np.float32)
        self.std = np.asarray(self.proc.image_processor.image_std, np.float32)
        self.tok = {}

    def __call__(self, im, classes=None):
        from PIL import Image
        torch = self.torch
        classes = list(classes or self.prompts)
        key = tuple(classes)
        if key not in self.tok:
            self.tok[key] = self.proc(text=[[self.prompts.get(c, c) for c in classes]], return_tensors="pt")
        tok = self.tok[key]
        w, h = im.size
        S = max(w, h)
        sq = Image.new("RGB", (S, S), (128, 128, 128))
        sq.paste(im, (0, 0))
        x = np.asarray(sq.resize((self.size, self.size), Image.BILINEAR), np.float32) / 255.0
        pix = torch.from_numpy(((x - self.mean) / self.std).transpose(2, 0, 1)[None].copy())
        with torch.no_grad():
            out = self.model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"], pixel_values=pix,
                             interpolate_pos_encoding=(self.size != 960))
        lg = out.logits[0].sigmoid().max(-1)
        sc, lab = lg.values.numpy(), lg.indices.numpy()
        bx = out.pred_boxes[0].numpy()
        keep = sc > 0.05
        dets = []
        for s_, l_, b in zip(sc[keep], lab[keep], bx[keep]):
            cx, cy, bw, bh = (b * S).tolist()
            dets.append((classes[int(l_)], float(s_), [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]))
        return nms(dets)


def nms(dets, iou_max=0.5):
    """Per label, drop a box that overlaps a higher-scoring box of the same label."""
    def iou(a, b):
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        i = ix * iy
        return i / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)
    out = []
    for d in sorted(dets, key=lambda d: -d[1]):
        if all(o[0] != d[0] or iou(o[2], d[2]) < iou_max for o in out):
            out.append(d)
    return out


def _worker(key, words_prompts, q_in, q_out, threads):
    no_throttle()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    torch.set_num_threads(threads)
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
    if key.startswith("owlv2@"):
        det = Owl2(words_prompts, size=int(key.split("@")[1]))
    else:
        from det_bench import HFDet
        det = HFDet(key, prompts=dict(words_prompts))
    classes = [w for w, _ in words_prompts]
    from PIL import Image
    q_out.put(("ready", None, None, 0.0))
    while True:
        item = q_in.get()
        if item is None:
            break
        fid, rgb, classes_now = item
        t0 = time.time()
        dets = det(Image.fromarray(rgb), classes=classes_now or classes)
        q_out.put(("dets", fid, dets, time.time() - t0))


class Detector:
    """A pretrained detector in its own process: submit(frame) returns at once; poll() gives finished frames."""
    def __init__(self, key, words_prompts, threads=4, min_score=None):
        ctx = mp.get_context("spawn")
        self.q_in, self.q_out = ctx.Queue(maxsize=2), ctx.Queue()
        self.proc = ctx.Process(target=_worker, args=(key, list(words_prompts), self.q_in, self.q_out, threads),
                                daemon=True)
        self.proc.start()
        self.busy = False
        self.min_score = min_score or {}
        self.key = key
        self.latency = []

    def wait_ready(self, timeout=300):
        kind, *_ = self.q_out.get(timeout=timeout)
        assert kind == "ready"

    def submit(self, fid, rgb, classes=None):
        if self.busy:
            return False
        self.q_in.put((fid, rgb, classes))
        self.busy = True
        return True

    def poll(self):
        out = []
        while not self.q_out.empty():
            kind, fid, dets, dt = self.q_out.get()
            if kind == "dets":
                self.busy = False
                self.latency.append(dt)
                out.append((fid, [d for d in dets if d[1] >= self.min_score.get(d[0], 0.3)]))
        return out

    def close(self):
        try:
            self.q_in.put(None)
            self.proc.join(timeout=5)
        except Exception:
            pass
        if self.proc.is_alive():
            self.proc.terminate()


class SegStandIn:
    """Development scaffolding: boxes from the simulator's segmentation, with 15% misses and 6% box jitter.
    Never used for a measured result."""
    def __init__(self, geom_label, rng):
        self.geom_label, self.rng = geom_label, rng

    def __call__(self, seg):
        import mujoco
        out = []
        ids = seg[..., 0]
        typ = seg[..., 1]
        by_obj = {}
        for g, (obj, lab) in self.geom_label.items():
            by_obj.setdefault((obj, lab), []).append(g)
        for (obj, lab), gs in by_obj.items():
            sel = np.isin(ids, gs) & (typ == int(mujoco.mjtObj.mjOBJ_GEOM))
            if sel.sum() < 150 or self.rng.random() < 0.15:
                continue
            ys, xs = np.nonzero(sel)
            b = np.asarray([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)
            j = self.rng.normal(0, 0.06, 4) * np.asarray([b[2] - b[0], b[3] - b[1]] * 2)
            out.append((lab, float(self.rng.uniform(0.5, 0.95)), (b + j).tolist()))
        return out
