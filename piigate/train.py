"""Build / retrain / evaluate the text classifier.

  build_base()   synthetic corpus -> piigate/base_model.bin (shipped with the plugin)
  retrain()      corpus + your answers (x5) -> ~/.piigate/text_model.bin
  evaluate()     scores on the hand-written held-out set (evalset.py)
"""
from __future__ import annotations

import time

from . import corpus, store
from .detect import scan_text
from .evalset import EVAL
from .textmodel import BASE_FILE, TextModel, fit, raw_features

USER_WEIGHT = 5.0


def kinds_of(text: str) -> list[str]:
    return [f.kind for f in scan_text(text)]


def corpus_samples():
    return [(raw_features(t, kinds_of(t)), y, 1.0) for t, y in corpus.generate()]


def build_base() -> TextModel:
    t0 = time.time()
    samples = corpus_samples()
    m = fit(samples, info={"kind": "base", "corpus": len(samples),
                           "built": time.strftime("%Y-%m-%d")})
    m.save(BASE_FILE)
    m.info["seconds"] = round(time.time() - t0, 1)
    return m


def retrain() -> TextModel:
    fb = [f for f in store.load_feedback() if f.get("v")]
    samples = corpus_samples() + [({int(h): x for h, x in f["v"]}, f["y"], USER_WEIGHT) for f in fb]
    m = fit(samples, info={"kind": "user", "corpus": len(samples) - len(fb),
                           "user_examples": len(fb), "built": time.strftime("%Y-%m-%d %H:%M")})
    m.save(store.home() / "text_model.bin")
    return m


def evaluate(m: TextModel, threshold: float = 0.5) -> dict:
    rows = [(y, m.proba(t, kinds_of(t)), t) for y, t in EVAL]
    tp = sum(1 for y, p, _ in rows if y == 1 and p >= threshold)
    fn = sum(1 for y, p, _ in rows if y == 1 and p < threshold)
    fp = sum(1 for y, p, _ in rows if y == 0 and p >= threshold)
    tn = sum(1 for y, p, _ in rows if y == 0 and p < threshold)
    return {"threshold": threshold, "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "recall": tp / max(1, tp + fn), "precision": tp / max(1, tp + fp),
            "accuracy": (tp + tn) / len(rows),
            "missed": [t for y, p, t in rows if y == 1 and p < threshold],
            "false_alarms": [t for y, p, t in rows if y == 0 and p >= threshold],
            "rows": rows}
