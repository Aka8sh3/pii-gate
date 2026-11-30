"""Text extraction for attachments and file reads, all local.

Text formats use the standard library.  Images are OCR'd with Tesseract
and checked for faces (ocr.py); so are pictures embedded in Word /
PowerPoint / Excel files and PDF pages without a text layer.  If something
cannot be read, the status is 'unscannable' and the caller decides (strict
default: hold it).
"""
from __future__ import annotations

import email
import email.policy
import html
import os
import re
import tempfile
import zipfile
from pathlib import Path

from . import ocr

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp"}
OOXML = {
    ".docx": (r"word/(document|header\d*|footer\d*|footnotes|endnotes|comments)\.xml",),
    ".docm": (r"word/(document|header\d*|footer\d*|footnotes|endnotes|comments)\.xml",),
    ".dotx": (r"word/(document|header\d*|footer\d*)\.xml",),
    ".xlsx": (r"xl/sharedStrings\.xml", r"xl/worksheets/sheet\d+\.xml"),
    ".xlsm": (r"xl/sharedStrings\.xml", r"xl/worksheets/sheet\d+\.xml"),
    ".pptx": (r"ppt/slides/slide\d+\.xml", r"ppt/notesSlides/notesSlide\d+\.xml"),
    ".odt": (r"content\.xml",), ".ods": (r"content\.xml",), ".odp": (r"content\.xml",),
}
MEDIA_RE = re.compile(r"(word|ppt|xl)/media/[^/]+\.(png|jpe?g|bmp|gif|tiff?)$|Pictures/[^/]+\.(png|jpe?g)$", re.I)
_BREAK = re.compile(r"</(?:w:p|a:p|text:p|text:h|si|row|table:table-row)>|<w:br/>|<w:tab/>", re.I)
_CELL = re.compile(r"</(?:c|table:table-cell)>", re.I)
_TAG = re.compile(r"<[^>]+>")
BINARY_EXT = {".zip", ".7z", ".rar", ".msg", ".doc", ".xls", ".ppt", ".exe", ".dll", ".heic"}


def _xml_text(xml: str) -> str:
    xml = _BREAK.sub("\n", xml)
    xml = _CELL.sub("\t", xml)
    return html.unescape(_TAG.sub("", xml))


def _ocr_images(paths, cfg: dict, meta: dict, delete: bool) -> tuple[list[str], bool]:
    texts, ok = [], True
    for p in paths:
        try:
            t, faces, ran = ocr.scan_image(p, cfg)
            meta["faces"] += faces
            meta["ocr_images"] += 1
            ok = ok and ran
            if t.strip():
                texts.append(t)
        finally:
            if delete:
                try:
                    p.unlink()
                except OSError:
                    pass
    return texts, ok


def extract(path: Path, cfg: dict):
    """Return (text, status, meta).

    status: ok | unscannable | missing
    meta:   {"faces": n, "ocr_images": n, "ocr": bool}
    """
    max_bytes = int(cfg.get("max_scan_bytes", 8_000_000))
    meta = {"faces": 0, "ocr_images": 0, "ocr": False}
    try:
        size = path.stat().st_size
    except OSError:
        return "", "missing", meta
    ext = path.suffix.lower()
    try:
        if ext in IMAGE_EXT:
            meta["ocr"] = True
            texts, ok = _ocr_images([path], cfg, meta, delete=False)
            if not ok and not meta["faces"]:
                return "", "unscannable", meta
            return "\n".join(texts), "ok", meta

        if ext in OOXML:
            parts, media = [], []
            with zipfile.ZipFile(path) as z:
                for name in z.namelist():
                    if any(re.fullmatch(p, name) for p in OOXML[ext]):
                        parts.append(_xml_text(z.read(name).decode("utf-8", "replace")))
                    elif MEDIA_RE.search(name) and len(media) < int(cfg.get("ocr_max_images", 10)):
                        info = z.getinfo(name)
                        if info.file_size > 15_000:  # skip logos/icons
                            fd, tmp = tempfile.mkstemp(suffix=Path(name).suffix)
                            os.close(fd)
                            Path(tmp).write_bytes(z.read(name))
                            media.append(Path(tmp))
            if media and cfg.get("ocr", True):
                meta["ocr"] = True
                texts, _ = _ocr_images(media, cfg, meta, delete=True)
                parts += texts
            else:
                for m in media:
                    m.unlink()
            return "\n".join(parts)[:max_bytes], "ok", meta

        if ext == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError:
                return "", "unscannable", meta
            reader = PdfReader(str(path))
            out, total, blank = [], 0, []
            for i, page in enumerate(reader.pages):
                if i >= int(cfg.get("pdf_max_pages", 300)):
                    break
                t = page.extract_text() or ""
                if len(t.strip()) < 20:
                    blank.append(i)  # scanned page: no text layer
                out.append(t)
                total += len(t)
                if total > max_bytes:
                    break
            if blank and cfg.get("ocr", True):
                meta["ocr"] = True
                limit = int(cfg.get("ocr_max_pages", 15))
                imgs = ocr.pdf_page_images(path, blank[:limit])
                texts, ok = _ocr_images(imgs, cfg, meta, delete=True)
                out += texts
                if not ok and not "".join(out).strip():
                    return "", "unscannable", meta
                if len(blank) > limit:
                    meta["ocr_skipped_pages"] = len(blank) - limit
            elif blank and len(blank) == len(out) and size > 20_000:
                return "", "unscannable", meta
            return "\n".join(out), "ok", meta

        if ext == ".eml":
            msg = email.message_from_bytes(path.read_bytes()[:max_bytes], policy=email.policy.default)
            parts = ["%s: %s" % (h, msg.get(h, "")) for h in ("From", "To", "Cc", "Subject", "Date")]
            imgs = []
            for part in msg.walk():
                ctype = part.get_content_type()
                if ctype in ("text/plain", "text/html"):
                    try:
                        body = part.get_content()
                    except (LookupError, ValueError):
                        continue
                    if ctype == "text/html":
                        body = html.unescape(_TAG.sub(" ", body))
                    parts.append(body)
                elif ctype.startswith("image/") and len(imgs) < int(cfg.get("ocr_max_images", 10)):
                    data = part.get_payload(decode=True) or b""
                    if len(data) > 15_000:
                        fd, tmp = tempfile.mkstemp(suffix="." + ctype.split("/")[1])
                        os.close(fd)
                        Path(tmp).write_bytes(data)
                        imgs.append(Path(tmp))
            if imgs and cfg.get("ocr", True):
                meta["ocr"] = True
                parts += _ocr_images(imgs, cfg, meta, delete=True)[0]
            return "\n".join(parts), "ok", meta

        if ext in BINARY_EXT:
            return "", "unscannable", meta
        with open(path, "rb") as f:
            raw = f.read(max_bytes)
        if b"\x00" in raw[:8192]:
            if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
                return raw.decode("utf-16", "replace"), "ok", meta
            return "", "unscannable", meta
        try:
            return raw.decode("utf-8"), "ok", meta
        except UnicodeDecodeError:
            return raw.decode("cp1252", "replace"), "ok", meta
    except Exception:  # corrupt file, pypdf/zip errors ...
        return "", "unscannable", meta
