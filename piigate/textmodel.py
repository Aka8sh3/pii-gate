"""Text classifier: "does this text reveal something private about a person?"

Hashed TF-IDF features + logistic regression, pure Python (no numpy/sklearn),
so it runs in the hook on any machine.

Features (hashed into 2**18 buckets with crc32):
  w:<word>         word unigrams       (digits collapsed to a length token)
  b:<w1>_<w2>      word bigrams        ("my salary", "meine diagnose")
  c:<4-gram>       char 4-grams        (German compounds: krankmeldung, gehaltsabrechnung)
  k:<kind>         detector findings   (k:iban, k:email, k:health ...)

Training data: corpus.py (synthetic, labelled, DE+EN) plus your own answers
(#local = private, #notpii = harmless), weighted x5.  Your examples are
stored only as hashed feature vectors, never as text.
"""
from __future__ import annotations

import array
import json
import math
import random
import re
import zlib
from pathlib import Path

DIM = 1 << 18
MAX_CHARS = 20000
BASE_FILE = Path(__file__).resolve().parent / "base_model.bin"
_TOK = re.compile(r"[^\W\d_]+|\d+", re.U)
_UML = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})


def _h(s: str) -> int:
    return zlib.crc32(s.encode("utf-8")) & (DIM - 1)


def tokens(text: str) -> list[str]:
    out = []
    for t in _TOK.findall(text[:MAX_CHARS].lower().translate(_UML)):
        if t.isdigit():
            out.append("<n%d>" % min(len(t), 9))
        elif len(t) > 1:
            out.append(t)
    return out


def raw_features(text: str, kinds=()) -> dict[str, float]:
    """Feature strings with counts (used for explanations)."""
    f: dict[str, float] = {}
    toks = tokens(text)
    for i, t in enumerate(toks):
        f["w:" + t] = f.get("w:" + t, 0) + 1
        if i:
            k = "b:" + toks[i - 1] + "_" + t
            f[k] = f.get(k, 0) + 1
        if len(t) >= 5 and not t.startswith("<"):
            s = "^" + t + "$"
            for j in range(len(s) - 3):
                k = "c:" + s[j:j + 4]
                f[k] = f.get(k, 0) + 0.5
    for kd in kinds:
        f["k:" + kd] = f.get("k:" + kd, 0) + 1
    return f


def vectorize(raw: dict[str, float], idf) -> dict[int, float]:
    v: dict[int, float] = {}
    for k, c in raw.items():
        h = _h(k)
        v[h] = v.get(h, 0.0) + (1.0 + math.log(c)) if c >= 1 else v.get(h, 0.0) + c
    for h in v:
        v[h] *= idf[h]
    norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {h: x / norm for h, x in v.items()}


def _sig(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))


_STOP = {"is", "the", "to", "do", "how", "what", "who", "this", "that", "and", "for", "of",
         "in", "it", "is this", "who is", "ich", "habe", "das", "ist", "und", "ein", "eine",
         "der", "die", "mit", "can", "you", "me", "an", "on", "at", "be", "was"}


class TextModel:
    def __init__(self, w=None, idf=None, bias=0.0, info=None):
        self.w = w if w is not None else array.array("f", bytes(4 * DIM))
        self.idf = idf if idf is not None else array.array("f", [1.0]) * DIM
        self.bias = bias
        self.info = info or {}

    # ------------------------------------------------------------ io
    def save(self, path: Path) -> None:
        head = json.dumps({"bias": self.bias, "dim": DIM, "info": self.info}).encode()
        with open(path, "wb") as f:
            f.write(len(head).to_bytes(4, "little"))
            f.write(head)
            f.write(self.w.tobytes())
            f.write(self.idf.tobytes())

    @classmethod
    def load(cls, path: Path) -> "TextModel":
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(4), "little")
            head = json.loads(f.read(n))
            w = array.array("f")
            w.frombytes(f.read(4 * DIM))
            idf = array.array("f")
            idf.frombytes(f.read(4 * DIM))
        return cls(w, idf, head["bias"], head.get("info"))

    # ------------------------------------------------------------ use
    def proba_vec(self, v: dict[int, float]) -> float:
        return _sig(self.bias + sum(self.w[h] * x for h, x in v.items()))

    def proba(self, text: str, kinds=()) -> float:
        return self.proba_vec(vectorize(raw_features(text, kinds), self.idf))

    def explain(self, text: str, kinds=(), top: int = 4) -> list[str]:
        """Most incriminating readable features (words / word pairs / detector kinds)."""
        raw = raw_features(text, kinds)
        v = vectorize(raw, self.idf)
        scored = []
        for k in raw:
            if k.startswith("c:") or "<" in k or k[2:] in _STOP:
                continue
            h = _h(k)
            scored.append((self.w[h] * v.get(h, 0.0), k))
        scored.sort(reverse=True)
        out = []
        for s, k in scored:
            if s <= 0 or len(out) >= top:
                break
            out.append(k.split(":", 1)[1].replace("_", " "))
        return out


# ---------------------------------------------------------------- training

def fit(samples, epochs: int = 14, lr: float = 0.5, l2: float = 1e-6, seed: int = 7,
        info=None) -> TextModel:
    """samples: list of (raw_feature_dict | hashed_vector_dict, label, weight).

    Raw dicts (str keys) are used for idf; hashed vectors (int keys, from user
    feedback) are already normalised and reuse the idf from the raw ones.
    """
    rnd = random.Random(seed)
    df = array.array("f", bytes(4 * DIM))
    n_docs = 0
    for x, _, _ in samples:
        if x and isinstance(next(iter(x)), str):
            n_docs += 1
            for h in {_h(k) for k in x}:
                df[h] += 1
    idf = array.array("f", [math.log((n_docs + 1) / (d + 1)) + 1.0 for d in df])
    data = []
    for x, y, wt in samples:
        v = vectorize(x, idf) if x and isinstance(next(iter(x)), str) else {int(k): float(val) for k, val in x.items()}
        data.append((v, y, wt))
    pos = sum(wt for _, y, wt in data if y == 1) or 1.0
    neg = sum(wt for _, y, wt in data if y == 0) or 1.0
    cw = {1: (pos + neg) / (2 * pos), 0: (pos + neg) / (2 * neg)}

    w = array.array("f", bytes(4 * DIM))
    g2 = array.array("f", bytes(4 * DIM))
    bias, gb2 = 0.0, 0.0
    order = list(range(len(data)))
    for _ in range(epochs):
        rnd.shuffle(order)
        for i in order:
            v, y, wt = data[i]
            z = bias + sum(w[h] * x for h, x in v.items())
            g = (_sig(z) - y) * wt * cw[y]
            for h, x in v.items():
                gh = g * x + l2 * w[h]
                g2[h] += gh * gh
                w[h] -= lr * gh / math.sqrt(g2[h] + 1e-8)
            gb2 += g * g
            bias -= lr * g / math.sqrt(gb2 + 1e-8)
    return TextModel(w, idf, bias, info)


_cache: dict = {}


def load_active() -> TextModel | None:
    """The user's retrained model if present, else the shipped base model."""
    from . import store
    user = store.home() / "text_model.bin"
    path = user if user.exists() else BASE_FILE
    if not path.exists():
        return None
    key = (str(path), path.stat().st_mtime)
    if _cache.get("key") != key:
        _cache["key"], _cache["model"] = key, TextModel.load(path)
    return _cache["model"]
