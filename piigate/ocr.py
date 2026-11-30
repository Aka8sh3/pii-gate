"""Image scanning: OCR (Tesseract) and face detection (OpenCV YuNet).

Both run locally.  Tesseract is called as a program (no pip package needed);
the plugin ships deu+eng 'fast' language data in tessdata/.  Faces use the
YuNet CNN from the OpenCV model zoo (models/, MIT licence) and need
opencv-python(-headless) >= 4.8; without it, face detection is skipped and
reported in 'pii-gate status'.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESSDATA = ROOT / "tessdata"
YUNET = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def tesseract(cfg: dict) -> str | None:
    cand = [cfg.get("tesseract_cmd") or "", shutil.which("tesseract") or "",
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            str(Path.home() / "AppData/Local/Programs/Tesseract-OCR/tesseract.exe"),
            "/usr/bin/tesseract", "/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract"]
    for c in cand:
        if c and Path(c).is_file():
            return c
    return None


def _langs() -> tuple[str | None, str]:
    have = [l for l in ("deu", "eng") if (TESSDATA / (l + ".traineddata")).exists()]
    if have:
        return str(TESSDATA), "+".join(have)
    return None, "eng"


def _prepare(img_path: Path) -> tuple[Path, bool]:
    """Greyscale + upscale small images (screenshots OCR far better at 2x)."""
    try:
        from PIL import Image, ImageOps
    except ImportError:
        return img_path, False
    try:
        im = Image.open(img_path)
        im = ImageOps.exif_transpose(im).convert("L")
        if im.width < 1600:
            f = min(3.0, 1600 / max(1, im.width))
            im = im.resize((int(im.width * f), int(im.height * f)), Image.LANCZOS)
        fd, tmp = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        im.save(tmp)
        return Path(tmp), True
    except Exception:
        return img_path, False


def ocr_file(img_path: Path, cfg: dict) -> str | None:
    """OCR text of an image file, or None when Tesseract is missing/failed."""
    exe = tesseract(cfg)
    if not exe:
        return None
    src, is_tmp = _prepare(img_path)
    tdir, langs = _langs()
    cmd = [exe, str(src), "stdout", "-l", langs, "--psm", "3"]
    if tdir:
        cmd += ["--tessdata-dir", tdir]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=float(cfg.get("ocr_timeout_s", 60)),
                           creationflags=_NO_WINDOW)
        if p.returncode != 0:
            return None
        return p.stdout.decode("utf-8", "replace")
    except (OSError, subprocess.TimeoutExpired):
        return None
    finally:
        if is_tmp:
            try:
                src.unlink()
            except OSError:
                pass


_detector = None
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")


def faces_available() -> bool:
    try:
        import cv2  # noqa: F401
    except ImportError:
        return False
    return YUNET.exists()


def count_faces(img_path: Path, min_score: float = 0.8) -> int | None:
    """Number of faces, or None when OpenCV/YuNet is unavailable."""
    global _detector
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    if not YUNET.exists():
        return None
    try:
        data = np.fromfile(str(img_path), dtype=np.uint8)  # handles non-ASCII paths
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]
        scale = min(1.0, 1280 / max(h, w))
        if scale < 1.0:
            img = cv2.resize(img, (int(w * scale), int(h * scale)))
            h, w = img.shape[:2]
        if _detector is None:
            _detector = cv2.FaceDetectorYN.create(str(YUNET), "", (w, h), min_score, 0.3, 5000)
        _detector.setInputSize((w, h))
        _detector.setScoreThreshold(min_score)
        _, faces = _detector.detect(img)
        if faces is None:
            return 0
        # ignore tiny detections (icons, avatars in a busy screenshot stay counted if >= 24 px)
        return int(sum(1 for f in faces if min(f[2], f[3]) >= 24))
    except Exception:
        return None


def scan_image(img_path: Path, cfg: dict) -> tuple[str, int, bool]:
    """(ocr_text, faces, ok).  ok=False when OCR could not run."""
    text = ocr_file(img_path, cfg) if cfg.get("ocr", True) else None
    faces = count_faces(img_path) if cfg.get("faces", True) else 0
    return (text or ""), (faces or 0), text is not None


def pdf_page_images(pdf: Path, pages: list[int], dpi: int = 200):
    """Yield temp PNG paths of the given PDF pages (PyMuPDF, else pypdf images)."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(str(pdf))
        for i in pages:
            if i >= doc.page_count:
                break
            pix = doc[i].get_pixmap(dpi=dpi)
            fd, tmp = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            pix.save(tmp)
            yield Path(tmp)
        doc.close()
        return
    except ImportError:
        pass
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(pdf))
        for i in pages:
            if i >= len(reader.pages):
                break
            for im in reader.pages[i].images:
                fd, tmp = tempfile.mkstemp(suffix=Path(im.name).suffix or ".png")
                os.close(fd)
                Path(tmp).write_bytes(im.data)
                yield Path(tmp)
    except Exception:
        return
