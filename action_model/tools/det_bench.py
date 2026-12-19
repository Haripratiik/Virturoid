"""Score pretrained detectors on a labelled set (det_images.py): per class, recall of visible objects at IoU >= 0.5
and false detections per image, at the score threshold with the best F1; and CPU time per image.
usage: python -I det_bench.py SETDIR MODEL [MODEL ...]   (MODEL: owlvit, owlv2, gdino, omdet, yolox)"""
import json
import os
import sys
import time

import numpy as np
from PIL import Image

CLASSES = ["door", "box", "shelf"]
PROMPTS = {"door": "a door", "box": "a cardboard box", "shelf": "a shelf"}
HF = {"owlvit": "google/owlvit-base-patch32", "owlv2": "google/owlv2-base-patch16-ensemble",
      "gdino": "IDEA-Research/grounding-dino-tiny", "omdet": "omlab/omdet-turbo-swin-tiny-hf"}
COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
        "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
        "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
        "hair drier", "toothbrush"]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(u, 1e-9)


def fair(b, w, h):
    """A visible object a detector can be asked for: at least 400 pixels, not filling the view edge to edge."""
    x0, y0, x1, y1 = b["box"]
    edges = (x0 <= 1) + (y0 <= 1) + (x1 >= w - 1) + (y1 >= h - 1)
    return b["pixels"] >= 400 and edges < 3 and (x1 - x0) * (y1 - y0) < 0.6 * w * h


class HFDet:
    def __init__(self, key, prompts=None):
        import torch
        from transformers import AutoProcessor
        torch.set_num_threads(int(os.environ.get("DET_THREADS", "8")))
        self.key, self.torch = key, torch
        self.prompts = prompts or PROMPTS
        repo = HF[key]
        self.proc = AutoProcessor.from_pretrained(repo)
        if key in ("owlvit", "owlv2"):
            from transformers import Owlv2ForObjectDetection, OwlViTForObjectDetection
            cls = OwlViTForObjectDetection if key == "owlvit" else Owlv2ForObjectDetection
        elif key == "gdino":
            from transformers import AutoModelForZeroShotObjectDetection as cls
        else:
            from transformers import OmDetTurboForObjectDetection as cls
        self.model = cls.from_pretrained(repo, use_safetensors=True).eval()

    def __call__(self, im, classes=None):
        torch = self.torch
        classes = classes or CLASSES
        texts = [self.prompts.get(c, c) for c in classes]
        with torch.no_grad():
            if self.key in ("owlvit", "owlv2"):
                inp = self.proc(text=[texts], images=im, return_tensors="pt")
                out = self.model(**inp)
                res = self.proc.post_process_grounded_object_detection(out, threshold=0.01, text_labels=[texts],
                                                                       target_sizes=torch.tensor([im.size[::-1]]))[0]
                labs = [classes[int(i)] for i in res["labels"]]
            elif self.key == "gdino":
                inp = self.proc(images=im, text=". ".join(texts) + ".", return_tensors="pt")
                out = self.model(**inp)
                res = self.proc.post_process_grounded_object_detection(out, inp.input_ids, threshold=0.05,
                                                                       text_threshold=0.05,
                                                                       target_sizes=[im.size[::-1]])[0]
                labs = []
                for t in res.get("text_labels", res.get("labels")):
                    t = str(t)
                    labs.append(next((c for c, p in zip(classes, texts) if c in t or p in t), t))
            else:
                inp = self.proc(images=im, text=texts, return_tensors="pt")
                out = self.model(**inp)
                res = self.proc.post_process_grounded_object_detection(out, text_labels=[texts], threshold=0.05,
                                                                       nms_threshold=0.5,
                                                                       target_sizes=[im.size[::-1]])[0]
                labs = [next((c for c, p in zip(classes, texts) if p == str(t) or c in str(t)), str(t))
                        for t in res["text_labels"]]
        return [(lab, float(s), [float(v) for v in b]) for lab, s, b in zip(labs, res["scores"], res["boxes"])]


class Yolox:
    """YOLOX-Nano trained on COCO (80 everyday classes; none is a door, box or shelf): what it calls our objects."""
    def __init__(self, path):
        import onnxruntime as ort
        self.s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0].name
        self.size = 416

    def __call__(self, im):
        w, h = im.size
        r = min(self.size / w, self.size / h)
        img = np.full((self.size, self.size, 3), 114, np.float32)
        rs = np.asarray(im.convert("RGB").resize((int(w * r), int(h * r))), np.float32)[..., ::-1]
        img[:rs.shape[0], :rs.shape[1]] = rs
        out = self.s.run(None, {self.inp: img.transpose(2, 0, 1)[None]})[0][0]
        grids, strides = [], []
        for st in (8, 16, 32):
            n = self.size // st
            yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            grids.append(np.stack([xv, yv], -1).reshape(-1, 2))
            strides.append(np.full((n * n, 1), st))
        g, s = np.concatenate(grids), np.concatenate(strides)
        xy = (out[:, :2] + g) * s
        wh = np.exp(out[:, 2:4]) * s
        sc = out[:, 4:5] * out[:, 5:]
        cls, conf = sc.argmax(1), sc.max(1)
        keep = conf > 0.1
        boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1)[keep] / r
        return [(COCO[c], float(p), b.tolist()) for c, p, b in zip(cls[keep], conf[keep], boxes)]


def score(rows, dets):
    out = {}
    for c in CLASSES:
        gts = {i: [b for b in r["gt"] if b["label"] == c and fair(b, 512, 384)] for i, r in enumerate(rows)}
        n_gt = sum(len(v) for v in gts.values())
        best = None
        for th in np.round(np.arange(0.02, 0.9, 0.02), 2):
            tp = fp = 0
            for i in range(len(rows)):
                ds = [d for d in dets[i] if d[0] == c and d[1] >= th]
                used = set()
                for lab, s_, b in sorted(ds, key=lambda d: -d[1]):
                    j = max(range(len(gts[i])), key=lambda j: iou(b, gts[i][j]["box"]), default=None)
                    if j is not None and j not in used and iou(b, gts[i][j]["box"]) >= 0.5:
                        used.add(j)
                        tp += 1
                    else:
                        # a detection on a hidden or edge-filling object of the right class is not counted as false
                        allg = [g for g in rows[i]["gt"] if g["label"] == c]
                        if not any(iou(b, g["box"]) >= 0.3 for g in allg):
                            fp += 1
            rec = tp / max(n_gt, 1)
            prec = tp / max(tp + fp, 1)
            f1 = 2 * rec * prec / max(rec + prec, 1e-9)
            if best is None or f1 > best[0]:
                best = (f1, th, rec, fp / len(rows), prec)
        out[c] = {"n": n_gt, "f1": round(best[0], 2), "th": float(best[1]), "recall": round(best[2], 2),
                  "false_per_img": round(best[3], 2), "precision": round(best[4], 2)}
    return out


def main(setdir, models):
    rows = json.load(open(os.path.join(setdir, "labels.json")))
    ims = [Image.open(os.path.join(setdir, r["file"])).convert("RGB") for r in rows]
    for key in models:
        det = Yolox(os.environ["YOLOX_ONNX"]) if key == "yolox" else HFDet(key)
        det(ims[0])
        t0 = time.time()
        dets = [det(im) for im in ims]
        dt = (time.time() - t0) / len(ims)
        json.dump(dets, open(os.path.join(setdir, f"dets_{key}.json"), "w"))
        if key == "yolox":
            from collections import Counter
            names = {c: Counter() for c in CLASSES}
            for r, ds in zip(rows, dets):
                for g in r["gt"]:
                    if not fair(g, 512, 384):
                        continue
                    hit = [d for d in ds if d[1] >= 0.3 and iou(d[2], g["box"]) >= 0.5]
                    names[g["label"]][hit[0][0] if hit else "(nothing)"] += 1
            print(f"yolox  {dt * 1000:.0f} ms/image; what COCO YOLOX-Nano calls each object (score >= 0.3, IoU >= 0.5): "
                  + "; ".join(f"{c}: {dict(v.most_common(4))}" for c, v in names.items()), flush=True)
            continue
        s = score(rows, dets)
        json.dump(s, open(os.path.join(setdir, f"score_{key}.json"), "w"))
        print(f"{key:<6} {dt * 1000:.0f} ms/image  " + "  ".join(
            f"{c}: recall {v['recall']:.2f} false/img {v['false_per_img']:.2f} (n {v['n']}, th {v['th']})"
            for c, v in s.items()), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
