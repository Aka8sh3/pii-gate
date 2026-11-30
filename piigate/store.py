"""Local state in %USERPROFILE%\\.piigate (override with PIIGATE_HOME).

config.json     settings
salt            random salt for the about-me hashes
about_me.json   your own values, stored only as salted SHA-256 hashes
feedback.jsonl  learning examples: hashed feature vectors + label, never text
text_model.bin  your retrained classifier (else the shipped base model is used)
pending/        the last blocked prompt per session (plain text, local only)
allow.json      files you approved for a session (path + sha256)
answers/        answers from the local AI
cache.json      scan results per file (path, size, mtime)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import time
import unicodedata
from pathlib import Path

DEFAULTS = {
    "strict": True,               # hold a prompt on ANY personal value (e-mail, phone, address ...)
    "strict_reads": True,         # same for files Claude reads, limited to read_value_kinds
    # personal values that hold a FILE READ in strict mode.  Generic work e-mails and
    # bare checksum-valid numbers are left out: they sit in almost every code repo.
    "read_value_kinds": ["email_private", "phone", "address", "postcode_city", "person", "bic"],
    "text_threshold": 0.3,        # classifier probability that holds a prompt
    "read_text_threshold": 0.5,   # ... that gates a file read
    "read_action": "auto",        # auto | ask | deny | off
    "attach_unscannable": "block",  # block | allow  (attachments pii-gate cannot read)
    "read_unscannable": "block",  # block | allow  (files Claude reads)
    "ocr": True,                  # OCR images, scanned PDF pages, pictures inside Office files
    "faces": True,                # detect faces in images (needs opencv-python-headless)
    "ocr_max_pages": 15,
    "ocr_max_images": 10,
    "ocr_timeout_s": 60,
    "tesseract_cmd": "",          # empty = find it automatically
    "local_model": "qwen2.5:7b",
    "ollama_url": "http://127.0.0.1:11434",
    "local_timeout_s": 280,
    "local_max_chars": 30000,
    "max_scan_bytes": 8000000,
    "pdf_max_pages": 300,
    "pending_minutes": 30,
    "read_ignore": [],
}


def home() -> Path:
    p = Path(os.environ.get("PIIGATE_HOME") or (Path.home() / ".piigate"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- config

def load_config() -> dict:
    cfg = dict(DEFAULTS)
    cfg.update(_read_json(home() / "config.json", {}))
    return cfg


def set_config(key: str, value: str) -> dict:
    if key not in DEFAULTS:
        raise KeyError("unknown setting %r; known: %s" % (key, ", ".join(DEFAULTS)))
    cur = _read_json(home() / "config.json", {})
    d = DEFAULTS[key]
    if isinstance(d, bool):
        v = value.lower() in ("1", "true", "yes", "on")
    elif isinstance(d, int) and not isinstance(d, bool):
        v = int(value)
    elif isinstance(d, float):
        v = float(value)
    elif isinstance(d, list):
        v = [s.strip() for s in value.split(";") if s.strip()]
    else:
        v = value
    cur[key] = v
    _write_json(home() / "config.json", cur)
    return cur


# ---------------------------------------------------------------- about-me

def _salt() -> bytes:
    p = home() / "salt"
    if not p.exists():
        p.write_text(secrets.token_hex(32), encoding="ascii")
    return p.read_text(encoding="ascii").strip().encode()


_UML = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})


def norm_text(s: str) -> str:
    s = s.lower().translate(_UML)
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if c.isalnum())


def norm_number(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", s).upper()


KINDS = {
    "text": "name, street, city, employer ... (matched as 1-4 consecutive words)",
    "number": "IBAN, account, ID, passport, tax or insurance number",
    "phone": "phone number (last 9 digits are matched, any format)",
    "date": "date of birth or other private date",
    "email": "e-mail address",
}
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_NUMRUN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9 ./\-]{2,60}[A-Za-z0-9])?")


class AboutMe:
    """The user's own values, as salted hashes only."""

    def __init__(self):
        self.path = home() / "about_me.json"
        self.entries = _read_json(self.path, [])
        self._salt = _salt()
        self._index = {}
        for e in self.entries:
            self._index[(e["kind"], e["hash"])] = e

    def h(self, kind: str, value: str) -> str:
        return hashlib.sha256(self._salt + kind.encode() + b":" + value.encode("utf-8")).hexdigest()

    @staticmethod
    def normalise(kind: str, value: str):
        if kind == "text":
            words = [norm_text(w) for w in _TOKEN.findall(value)]
            words = [w for w in words if w]
            return "".join(words), len(words)
        if kind == "number":
            v = norm_number(value)
            return v, len(v)
        if kind == "phone":
            d = re.sub(r"\D", "", value)
            return d[-9:], 9
        if kind == "date":
            from .detect import find_dates
            hits = list(find_dates(value))
            if not hits:
                raise ValueError("could not read that date; try 12.03.1990 or 1990-03-12")
            return hits[0][2], 8
        if kind == "email":
            v = value.strip().lower()
            return v, len(v)
        raise ValueError("unknown kind %r" % kind)

    def add(self, kind: str, value: str, label: str) -> None:
        v, size = self.normalise(kind, value)
        if len(v) < 4:
            raise ValueError("too short to match safely (need at least 4 characters)")
        if kind == "text" and size > 4:
            raise ValueError("use at most 4 words per entry")
        e = {"kind": kind, "hash": self.h(kind, v), "size": size, "label": label,
             "added": time.strftime("%Y-%m-%d")}
        if (kind, e["hash"]) not in self._index:
            self.entries.append(e)
            self._index[(kind, e["hash"])] = e
            _write_json(self.path, self.entries)

    def remove(self, idx: int) -> dict:
        e = self.entries.pop(idx)
        _write_json(self.path, self.entries)
        return e

    def clear(self) -> None:
        self.entries = []
        _write_json(self.path, [])

    # -------------------------------------------------------------- matching
    def match(self, text: str, find_dates, email_re):
        """Yield (start, end, label) for every hit of a stored value."""
        if not self.entries:
            return
        kinds = {e["kind"] for e in self.entries}
        if "text" in kinds:
            toks = [(m.start(), m.end(), norm_text(m.group(0))) for m in _TOKEN.finditer(text)]
            toks = [t for t in toks if t[2]]
            sizes = sorted({e["size"] for e in self.entries if e["kind"] == "text"})
            for i in range(len(toks)):
                for n in sizes:
                    if i + n > len(toks):
                        break
                    v = "".join(t[2] for t in toks[i:i + n])
                    e = self._index.get(("text", self.h("text", v)))
                    if e:
                        yield toks[i][0], toks[i + n - 1][1], e["label"]
        if "number" in kinds or "phone" in kinds:
            nsizes = sorted({e["size"] for e in self.entries if e["kind"] == "number"})
            for m in _NUMRUN.finditer(text):
                raw = m.group(0)
                if sum(c.isdigit() for c in raw) < 4:
                    continue
                v = norm_number(raw)
                for L in nsizes:
                    for j in range(0, len(v) - L + 1):
                        e = self._index.get(("number", self.h("number", v[j:j + L])))
                        if e:
                            yield m.start(), m.end(), e["label"]
                if "phone" in kinds:
                    d = re.sub(r"\D", "", raw)
                    for j in range(0, len(d) - 8):
                        e = self._index.get(("phone", self.h("phone", d[j:j + 9])))
                        if e:
                            yield m.start(), m.end(), e["label"]
                            break
        if "date" in kinds:
            for s, e_, ymd in find_dates(text):
                e = self._index.get(("date", self.h("date", ymd)))
                if e:
                    yield s, e_, e["label"]
        if "email" in kinds:
            for m in email_re.finditer(text):
                e = self._index.get(("email", self.h("email", m.group(0).lower())))
                if e:
                    yield m.start(), m.end(), e["label"]


# ---------------------------------------------------------------- pending prompt

def _sid(session_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", session_id or "default")[:80]


def save_pending(session_id: str, data: dict) -> None:
    data = dict(data, ts=time.time())
    _write_json(home() / "pending" / (_sid(session_id) + ".json"), data)


def load_pending(session_id: str, minutes: int):
    p = home() / "pending" / (_sid(session_id) + ".json")
    d = _read_json(p, None)
    if d and time.time() - d.get("ts", 0) <= minutes * 60:
        return d
    return None


def clear_pending(session_id: str) -> None:
    try:
        (home() / "pending" / (_sid(session_id) + ".json")).unlink()
    except OSError:
        pass


def prune_pending(minutes: int) -> None:
    for p in (home() / "pending").glob("*.json") if (home() / "pending").exists() else []:
        d = _read_json(p, {})
        if time.time() - d.get("ts", 0) > minutes * 60:
            try:
                p.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------- allow list

def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def allow_files(session_id: str, paths) -> None:
    p = home() / "allow.json"
    d = _read_json(p, {})
    now = time.time()
    d = {k: v for k, v in d.items() if now - v.get("ts", 0) < 2 * 86400}
    ent = d.setdefault(_sid(session_id), {"ts": now, "files": {}})
    ent["ts"] = now
    for path in paths:
        try:
            ent["files"][str(Path(path).resolve()).lower()] = file_sha(Path(path))
        except OSError:
            pass
    _write_json(p, d)


def is_allowed(session_id: str, path: Path) -> bool:
    d = _read_json(home() / "allow.json", {})
    ent = d.get(_sid(session_id))
    if not ent:
        return False
    sha = ent["files"].get(str(path.resolve()).lower())
    try:
        return bool(sha) and sha == file_sha(path)
    except OSError:
        return False


# ---------------------------------------------------------------- feedback

def add_feedback(v: dict, y: int, source: str) -> None:
    """v: hashed feature vector {bucket: value} - never the text itself."""
    rec = {"v": [[int(h), round(float(x), 5)] for h, x in v.items()], "y": int(y),
           "src": source, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(home() / "feedback.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def load_feedback() -> list:
    p = home() / "feedback.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


# ---------------------------------------------------------------- scan cache

def cache_get(path: Path):
    try:
        st = path.stat()
    except OSError:
        return None
    d = _read_json(home() / "cache.json", {})
    e = d.get(str(path.resolve()).lower())
    if e and e["size"] == st.st_size and e["mtime"] == st.st_mtime:
        return e["result"]
    return None


def cache_put(path: Path, result: dict) -> None:
    try:
        st = path.stat()
    except OSError:
        return
    p = home() / "cache.json"
    d = _read_json(p, {})
    if len(d) > 500:
        d = dict(list(d.items())[-400:])
    d[str(path.resolve()).lower()] = {"size": st.st_size, "mtime": st.st_mtime, "result": result}
    _write_json(p, d)


def save_answer(text: str) -> Path:
    p = home() / "answers" / time.strftime("%Y%m%d-%H%M%S.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p
