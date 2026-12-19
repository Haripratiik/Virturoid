"""WORDS -> MEANINGS (motion_bands ids). A command is cut into segments at "then"-words (one after another)
and each segment into clauses at punctuation and joining words; each clause is read into meanings by one of:

  nearest   pure vector search: the development phrase (band_exemplars.EX) nearest the clause's sentence vector
            (text_vec, MiniLM), its meanings taken if the cosine is at least 0.5
  dense     a learned head: one logistic regression per meaning on the clause's sentence vector
  hybrid    the same head on the sentence vector plus word and word-pair counts (tf-idf), so words the sentence vector
            nearly ignores ("left" against "right") still count

Within a segment an exclusive group (speed, flight, pattern ...) keeps its most probable meaning.
"""
import re

import numpy as np

from band_exemplars import EX
from motion_bands import BANDS

THEN = re.compile(r"\s*(?:,\s*)?\b(?:and then|then|after that|afterwards|afterward|followed by|and finally|finally|"
                  r"next|once that's done|once done)\b\s*,?\s*", re.I)
SPLIT = re.compile(r"\s*[,;:.!?]+\s*|\s+\b(?:and|but|while|plus|also)\b\s+|\s+(?=\b(?:with|without|keeping|"
                   r"making sure|at a|at an|at full|at top|in a|so that)\b)", re.I)
BAND_IDS = [b for b in BANDS]


def segments(text):
    parts = [p.strip(" ,.;") for p in THEN.split(text) if p and p.strip(" ,.;")]
    return parts or [text.strip()]


def clauses(seg):
    out = [c.strip() for c in SPLIT.split(seg) if c and c.strip() and len(c.strip()) > 1]
    return out or [seg]


def compose(examples, n=1500, seed=0):
    """Meanings add up: random pairs of development phrases joined into one clause carry the union of their meanings
    (never two meanings of one exclusive group, never two filler or outside phrases). Only the learned heads see
    these; the nearest-phrase reader keeps the phrases as written."""
    rng = np.random.default_rng(seed)
    pool = [(t, set(b)) for t, b in examples if b and "unsupported" not in b]
    out = []
    while len(out) < n:
        (t1, b1), (t2, b2) = (pool[i] for i in rng.choice(len(pool), 2, replace=False))
        u = b1 | b2
        groups = [BANDS[b][0] for b in u if BANDS[b][1]]
        if len(groups) != len(set(groups)):
            continue
        join = str(rng.choice([" ", " ", " and ", ", ", " while ", " with "]))
        if join == " with " and t2.startswith("with "):
            join = " "
        out.append((t1 + join + t2, sorted(u)))
    return out


class Reader:
    def __init__(self, kind="hybrid", examples=EX):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        from text_vec import encode
        self.kind = kind
        if kind != "nearest":
            examples = list(examples) + compose(examples)
        self.texts = [t for t, _ in examples]
        self.labels = [set(b) for _, b in examples]
        self.E = encode(self.texts)
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1).fit(self.texts)
        X = self._feats(self.texts, self.E)
        self.heads = {}
        for b in BAND_IDS:
            y = np.asarray([b in lab for lab in self.labels], int)
            if y.sum() == 0:
                continue
            self.heads[b] = LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000).fit(X, y)

    def _feats(self, texts, E):
        if self.kind == "dense":
            return E
        S = self.tfidf.transform(texts).toarray()
        return np.hstack([E, 1.5 * S])

    def read_clauses(self, cls):
        from text_vec import encode
        E = encode(cls)
        out = []
        if self.kind == "nearest":
            sim = E @ self.E.T
            for i, c in enumerate(cls):
                j = int(np.argmax(sim[i]))
                bands = sorted(self.labels[j]) if sim[i, j] >= 0.5 else []
                out.append({"clause": c, "bands": bands, "p": {b: round(float(sim[i, j]), 3) for b in bands},
                            "nearest": self.texts[j]})
            return out
        X = self._feats(cls, E)
        P = {b: h.predict_proba(X)[:, 1] for b, h in self.heads.items()}
        for i, c in enumerate(cls):
            bands = [b for b in P if P[b][i] >= 0.5]
            out.append({"clause": c, "bands": sorted(bands), "p": {b: round(float(P[b][i]), 3) for b in bands}})
        return out

    def read(self, text):
        """{"segments": [{"text", "bands", "clauses"}]}; bands resolved per exclusive group."""
        segs = []
        for sg in segments(text):
            cl = self.read_clauses(clauses(sg))
            best = {}
            for c in cl:
                for b in c["bands"]:
                    best[b] = max(best.get(b, 0.0), c["p"].get(b, 0.0))
            keep = set(best)
            for b in list(best):
                g, excl = BANDS[b][0], BANDS[b][1]
                if excl:
                    rivals = [o for o in best if BANDS[o][0] == g and BANDS[o][1]]
                    if max(rivals, key=lambda o: best[o]) != b:
                        keep.discard(b)
            segs.append({"text": sg, "bands": sorted(keep), "clauses": cl})
        return {"segments": segs}


if __name__ == "__main__":
    import sys
    R = {k: Reader(k) for k in ("nearest", "dense", "hybrid")}
    for t in sys.argv[1:] or ["lift your front left leg", "lift your front right leg", "raise the left hind paw",
                               "trot briskly with high steps and keep your back level",
                               "walk slowly, then break into a run"]:
        print(t)
        for k, r in R.items():
            print(f"  {k:8s}", [s["bands"] for s in r.read(t)["segments"]])
