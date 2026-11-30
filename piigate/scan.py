"""Scan a prompt plus its @file attachments, or a single file, and decide.

Decision (decide()):
  1. any strong finding (check-digit IDs, DOB, secrets, your own details,
     faces, ID documents on images, pasted images)        -> hold
  2. strict mode: any personal VALUE (e-mail, phone, address, name with
     title, BIC, ID-like number)                          -> hold
  3. an attachment that could not be read                 -> hold
  4. text classifier says private (>= text_threshold)     -> hold
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from . import store, textmodel
from .detect import LABELS, STRONG_KINDS, VALUE_KINDS, Finding, scan_text
from .extract import extract

# @file, @"path with spaces", @src/x.py#L10-20
AT_RE = re.compile(r'(?:(?<=\s)|^)@(?:"([^"]+)"|(\S+))')


def attachments_in(prompt: str, cwd: str) -> list[Path]:
    out, seen = [], set()
    for m in AT_RE.finditer(prompt):
        raw = (m.group(1) or m.group(2)).rstrip(".,;:)")
        raw = re.sub(r"#L\d+(-\d+)?$", "", raw)
        p = Path(raw)
        if not p.is_absolute():
            p = Path(cwd or ".") / p
        try:
            if p.is_file() and str(p.resolve()).lower() not in seen:
                seen.add(str(p.resolve()).lower())
                out.append(p.resolve())
        except OSError:
            pass
    return out


@dataclass
class Result:
    findings: list[Finding] = field(default_factory=list)
    strong: bool = False
    values: bool = False
    unscannable: list[str] = field(default_factory=list)
    text_score: float = 0.0
    text_reasons: list[str] = field(default_factory=list)
    texts: dict = field(default_factory=dict)  # source -> text
    notes: list[str] = field(default_factory=list)

    @property
    def kinds(self) -> list[str]:
        return [f.kind for f in self.findings]

    def summary_lines(self, limit: int = 12) -> list[str]:
        groups: dict[tuple[str, str], list[str]] = {}
        for f in self.findings:
            groups.setdefault((f.kind, f.source), []).append(f.masked)
        order = sorted(groups, key=lambda k: (k[0] not in STRONG_KINDS, k[0] not in VALUE_KINDS, k[0]))
        lines = []
        for kind, src in order[:limit]:
            vals = groups[(kind, src)]
            shown = ", ".join(dict.fromkeys(vals[:3])) + (" …" if len(vals) > 3 else "")
            lines.append("  • %s — %s — in %s" % (LABELS[kind], shown, src))
        if len(order) > limit:
            lines.append("  • … and %d more" % (len(order) - limit))
        for name in self.unscannable:
            lines.append("  • %s — %s" % (LABELS["unscannable"], name))
        return lines


def _classify(res: Result, cfg: dict) -> None:
    m = textmodel.load_active()
    if m is None:
        return
    text = "\n".join(res.texts.values())
    res.text_score = m.proba(text, res.kinds)
    res.text_reasons = m.explain(text, res.kinds) if res.text_score >= 0.2 else []


def decide(res: Result, cfg: dict, read: bool = False) -> bool:
    if res.strong or res.unscannable:
        return True
    if read:
        if cfg["strict_reads"] and any(k in cfg["read_value_kinds"] for k in res.kinds):
            return True
    elif res.values and cfg["strict"]:
        return True
    return res.text_score >= cfg["read_text_threshold" if read else "text_threshold"]


# the classifier learned from prose (prompts); on source code it is noise, so file
# reads only run it on prose-like files.  The value detectors check everything.
PROSE_EXT = {".txt", ".md", ".rst", ".docx", ".docm", ".dotx", ".odt", ".rtf", ".pdf",
             ".eml", ".pptx", ".odp", ".html", ".htm", ".png", ".jpg", ".jpeg", ".gif",
             ".bmp", ".tif", ".tiff", ".webp", ""}


def _finish(res: Result, cfg: dict, classify: bool = True) -> Result:
    res.strong = any(f.strong for f in res.findings)
    res.values = any(f.kind in VALUE_KINDS for f in res.findings)
    if classify:
        _classify(res, cfg)
    return res


def _scan_path(p: Path, cfg: dict, res: Result, about, unscannable_holds: bool) -> None:
    text, status, meta = extract(p, cfg)
    name = p.name
    if meta.get("faces"):
        res.findings.append(Finding("face", True, 0, 0, "%d face(s)" % meta["faces"], name, False))
    if meta.get("ocr_skipped_pages"):
        res.notes.append("%s: OCR stopped after %d pages" % (name, cfg["ocr_max_pages"]))
    if status != "ok":
        if unscannable_holds:
            res.unscannable.append(name)
        return
    res.texts[name] = text
    res.findings += scan_text(text, name, about, ocr=meta.get("ocr", False))


def scan_prompt(prompt: str, cwd: str, cfg: dict, about=None) -> tuple[Result, list[Path]]:
    about = about if about is not None else store.AboutMe()
    res = Result()
    res.texts["prompt"] = prompt
    res.findings += scan_text(prompt, "prompt", about)
    files = attachments_in(prompt, cwd)
    for p in files:
        _scan_path(p, cfg, res, about, cfg["attach_unscannable"] == "block")
    return _finish(res, cfg), files


def _model_key() -> str:
    p = store.home() / "text_model.bin"
    p = p if p.exists() else textmodel.BASE_FILE
    try:
        return "%s:%s" % (p.name, p.stat().st_mtime)
    except OSError:
        return "none"


def hold_from(r: dict, cfg: dict) -> bool:
    """Re-apply the current settings to a cached file result."""
    vals = cfg["strict_reads"] and any(k in cfg["read_value_kinds"] for k in r.get("kinds", []))
    return bool(r["strong"] or r["unscannable"] or vals
                or r["text_score"] >= cfg["read_text_threshold"])


def scan_file(path: Path, cfg: dict, about=None, use_cache: bool = True) -> dict:
    """Compact result for the read gate, cached by path + size + mtime."""
    if use_cache:
        hit = store.cache_get(path)
        if hit is not None and hit.get("v") == 3 and hit.get("model") == _model_key():
            hit["hold"] = hold_from(hit, cfg)
            return hit
    res = Result()
    _scan_path(path, cfg, res, about if about is not None else store.AboutMe(),
               cfg["read_unscannable"] == "block")
    _finish(res, cfg, classify=path.suffix.lower() in PROSE_EXT)
    counts: dict[str, int] = {}
    for f in res.findings:
        counts[f.kind] = counts.get(f.kind, 0) + 1
    out = {"v": 3, "unscannable": bool(res.unscannable), "counts": counts,
           "strong": sorted({f.kind for f in res.findings if f.strong}),
           "values": res.values, "kinds": sorted(counts), "text_score": round(res.text_score, 3),
           "reasons": res.text_reasons[:3],
           "masked": [[f.kind, f.masked] for f in res.findings
                      if f.strong or f.kind in VALUE_KINDS][:6]}
    out["model"] = _model_key()
    out["hold"] = decide(res, cfg, read=True)
    if use_cache:
        store.cache_put(path, out)
    return out
