"""A file store for motion clips: one npz per clip, one JSON line per clip in an index, one JSON file per body.

The root is always passed in. There is no default location, on purpose: the flywheel bank leaked experiment rows
twice through destinations a module computed for itself, so this store writes only where its caller says.

Layout under ``root``::

    index.jsonl              one MotionClipMeta per line, append-only
    clips/<clip_id>.npz      the arrays named in motion_tokens.CLIP_ARRAYS
    bodies/<body_id>.json    the body's RobotGene (so a clip can be replayed on the body that recorded it)

Clip ids are content hashes, so adding the same clip twice writes nothing the second time.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from virturoid.schemas.motion_tokens import CLIP_ARRAYS, MotionClipMeta


class TrajectoryStore:
    INDEX = "index.jsonl"

    def __init__(self, root):
        if root is None or str(root) == "":
            raise ValueError("TrajectoryStore needs an explicit root directory")
        self.root = Path(root)
        (self.root / "clips").mkdir(parents=True, exist_ok=True)
        (self.root / "bodies").mkdir(parents=True, exist_ok=True)
        self._metas: dict[str, MotionClipMeta] | None = None

    # ------------------------------------------------------------------ bodies
    def add_body(self, body_id: str, gene, *, label: str = "") -> Path:
        """Keep the gene a body's clips were recorded on. Writing the same body again is a no-op."""
        path = self.root / "bodies" / f"{body_id}.json"
        if not path.exists():
            payload = {"body_id": body_id, "label": label, "gene": gene.to_dict()}
            _atomic_write_text(path, json.dumps(payload, sort_keys=True))
        return path

    def load_gene(self, body_id: str):
        from virturoid.schemas.gene import RobotGene
        payload = json.loads((self.root / "bodies" / f"{body_id}.json").read_text(encoding="utf-8"))
        return RobotGene.from_dict(payload["gene"])

    def body_ids(self) -> list[str]:
        return sorted({m.body_id for m in self._index().values()})

    # ------------------------------------------------------------------ clips
    def has(self, clip_id: str) -> bool:
        return clip_id in self._index()

    def add(self, meta: MotionClipMeta, arrays: dict) -> str:
        """Validate and write one clip. Returns its id. Raises on a clip that does not match its own metadata."""
        import numpy as np
        check = meta.validate()
        if not check.ok:
            raise ValueError("invalid clip metadata: " + "; ".join(i.message for i in check.issues
                                                                   if i.severity == "error"))
        problems = check_arrays(meta, arrays)
        if problems:
            raise ValueError("clip arrays do not match the metadata: " + "; ".join(problems))
        if self.has(meta.id):
            return meta.id
        path = self.root / "clips" / f"{meta.id}.npz"
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **{k: np.asarray(arrays[k]) for k in CLIP_ARRAYS})
        os.replace(tmp, path)
        with (self.root / self.INDEX).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(meta.to_dict(), sort_keys=True) + "\n")
        self._index()[meta.id] = meta
        return meta.id

    def load(self, clip_id: str) -> tuple[MotionClipMeta, dict]:
        import numpy as np
        meta = self._index()[clip_id]
        with np.load(self.root / "clips" / f"{clip_id}.npz") as z:
            arrays = {k: z[k] for k in z.files}
        return meta, arrays

    def metas(self, *, source: str | None = None, credible: bool | None = None,
              body_ids=None) -> list[MotionClipMeta]:
        wanted = set(body_ids) if body_ids is not None else None
        out = []
        for m in self._index().values():
            if source is not None and m.source != source:
                continue
            if credible is not None and m.credible != credible:
                continue
            if wanted is not None and m.body_id not in wanted:
                continue
            out.append(m)
        return sorted(out, key=lambda m: (m.body_id, m.id))

    def _index(self) -> dict[str, MotionClipMeta]:
        if self._metas is None:
            self._metas = {}
            path = self.root / self.INDEX
            if path.exists():
                for line in path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        d = json.loads(line)
                        self._metas[d["id"]] = MotionClipMeta(**d)
        return self._metas


def check_arrays(meta: MotionClipMeta, arrays: dict) -> list[str]:
    """Shape and finiteness problems between a clip's arrays and its metadata ([] when they agree)."""
    import numpy as np
    dims = {"T": int(meta.n_ticks), "N": int(meta.n_joints)}
    problems = []
    for name, spec in CLIP_ARRAYS.items():
        if name not in arrays:
            problems.append(f"missing array {name!r}")
            continue
        a = np.asarray(arrays[name])
        want = tuple(dims[d] if isinstance(d, str) else int(d) for d in spec)
        if a.shape != want:
            problems.append(f"{name} has shape {a.shape}, expected {want}")
        elif a.dtype.kind == "f" and not np.all(np.isfinite(a)):
            problems.append(f"{name} has non-finite values")
    return problems


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
