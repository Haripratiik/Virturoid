"""Put one trainer together as a single file that runs anywhere with a CUDA JAX and MuJoCo MJX.

The physics settings, the gait clock, the observation and the network live in one place (legs_core.py) and are read by
the trainers on the GPU and by the evaluator on the CPU. A training machine gets them as one file with the training
bodies packed inside, so nothing has to be installed there but JAX, MJX and optax.

usage: python train/assemble.py body OUT.py            the gait-conditioned teacher trainer (train_body.py)
       python train/assemble.py gb OUT.py [--bodies 128]   the general body network (train_gb.py)
then:  VRT_CFG='{"N": 4096, "iters": 2000, "seed": 0}' python OUT.py
       (VRT_CFG overrides any entry of the trainer's config; checkpoints and train_log.jsonl go to train_out/)"""
import argparse
import ast
import base64
import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as fh:
        return fh.read()


def pack_bodies(n):
    """Bodies 0 to n-1 of the generated family: {seed: {"xml", "p"}}, gzipped and base64-encoded."""
    from quad_family import body_xml
    out = {}
    for seed in range(n):
        xml, p = body_xml(seed)
        out[str(seed)] = {"xml": xml, "p": {k: float(v) for k, v in p.items()}}
    raw = json.dumps(out).encode()
    return base64.b64encode(gzip.compress(raw, mtime=0)).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=("body", "gb"))
    ap.add_argument("out")
    ap.add_argument("--bodies", type=int, default=128)
    a = ap.parse_args()
    parts = [read("train", "common.py"), read("legs_core.py")]
    if a.which == "gb":
        parts.append(read("gb_world.py"))
    parts.append(f'BODY_DATA = "{pack_bodies(a.bodies)}"')
    parts.append(read("train", f"train_{a.which}.py"))
    src = "\n".join(parts)
    ast.parse(src)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(src)
    print(f"{a.out}: {len(src)} characters, {a.bodies} bodies")


if __name__ == "__main__":
    main()
