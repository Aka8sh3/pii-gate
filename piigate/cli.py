"""pii-gate command line.

  pii-gate status                 settings, local AI, about-me count, model
  pii-gate me add                 add your own details (typed hidden, stored hashed)
  pii-gate me list | remove N | clear
  pii-gate scan <file> | -        show what pii-gate finds (values masked)
  pii-gate set <key> <value>      change a setting
  pii-gate train                  retrain the classifier with your #notpii / #local answers
  pii-gate eval                   measure the active classifier on the held-out test prompts
  pii-gate model                  which classifier is active and how it was trained
  pii-gate reset-model            drop your retrained model (back to the shipped one)
"""
from __future__ import annotations

import getpass
import os
import sys
from pathlib import Path

from . import local_ai, ocr, store, textmodel
from .detect import LABELS
from .scan import decide, scan_file, scan_prompt


def _p(*a):
    print(*a, flush=True)


def cmd_status() -> int:
    cfg = store.load_config()
    about = store.AboutMe()
    _p("pii-gate data folder : %s" % store.home())
    _p("python               : %s" % sys.executable)
    try:
        import pypdf  # noqa: F401
        _p("PDF scanning         : yes (pypdf %s)" % pypdf.__version__)
    except ImportError:
        _p("PDF scanning         : NO - run: %s -m pip install pypdf" % sys.executable)
    try:
        have = local_ai.models(cfg["ollama_url"])
        _p("local AI (Ollama)    : reachable; models: %s; will use: %s"
           % (", ".join(have) or "none", local_ai.pick_model(cfg)))
    except local_ai.LocalAIError as exc:
        _p("local AI (Ollama)    : %s" % exc)
    exe = ocr.tesseract(cfg)
    _p("image OCR            : %s" % (("yes (%s, languages %s)" % (exe, ocr._langs()[1])) if exe
                                     else "NO - install Tesseract OCR (winget install UB-Mannheim.TesseractOCR)"))
    _p("face detection       : %s" % ("yes (OpenCV YuNet)" if ocr.faces_available()
                                     else "NO - run: %s -m pip install opencv-python-headless" % sys.executable))
    m = textmodel.load_active()
    _p("text classifier      : %s" % (("%s model, %s" % (m.info.get("kind"), m.info.get("built"))) if m
                                     else "MISSING base_model.bin"))
    _p("about-me entries     : %d%s" % (len(about.entries),
                                        "" if about.entries else "  <- add yours: pii-gate me add"))
    fb = store.load_feedback()
    _p("your answers learned : %d (%d false alarms, %d private)"
       % (len(fb), sum(1 for f in fb if f["y"] == 0), sum(1 for f in fb if f["y"] == 1)))
    _p("settings:")
    for k, v in cfg.items():
        _p("  %-20s %s" % (k, v))
    return 0


def cmd_me(args) -> int:
    about = store.AboutMe()
    sub = args[0] if args else "list"
    if sub == "list":
        if not about.entries:
            _p("No entries. Add yours with: pii-gate me add")
        for i, e in enumerate(about.entries):
            _p("%2d  %-7s %-30s added %s" % (i, e["kind"], e["label"], e["added"]))
        return 0
    if sub == "clear":
        about.clear()
        _p("All about-me entries removed.")
        return 0
    if sub == "remove":
        e = about.remove(int(args[1]))
        _p("Removed: %s (%s)" % (e["label"], e["kind"]))
        return 0
    if sub == "add":
        if not sys.stdin.isatty() or os.environ.get("CLAUDECODE"):
            _p("Run 'pii-gate me add' yourself in a normal terminal (not through Claude): "
               "the values you type must never pass through an AI.")
            return 2
        _p("Your values are typed hidden and stored only as salted hashes in %s."
           % (store.home() / "about_me.json"))
        _p("Kinds:")
        kinds = list(store.KINDS)
        for i, k in enumerate(kinds, 1):
            _p("  %d  %-7s %s" % (i, k, store.KINDS[k]))
        while True:
            choice = input("\nKind number (Enter to finish): ").strip()
            if not choice:
                break
            try:
                kind = kinds[int(choice) - 1]
            except (ValueError, IndexError):
                _p("  pick 1-%d" % len(kinds))
                continue
            label = input("  Label shown in warnings (e.g. 'my IBAN', 'my street'): ").strip() or kind
            value = getpass.getpass("  Value (hidden): ")
            try:
                about.add(kind, value, label)
                _p("  saved.")
            except ValueError as exc:
                _p("  not saved: %s" % exc)
        _p("%d entries in total." % len(about.entries))
        return 0
    _p(__doc__)
    return 2


def cmd_scan(args) -> int:
    cfg = store.load_config()
    if not args:
        _p("usage: pii-gate scan <file> | -")
        return 2
    if args[0] == "-":
        res, _ = scan_prompt(sys.stdin.read(), os.getcwd(), cfg)
        _p("\n".join(res.summary_lines()) or "  no personal values found")
        _p("text classifier: %.0f%% private%s" % (100 * res.text_score,
           (" (" + ", ".join(res.text_reasons) + ")") if res.text_reasons else ""))
        _p("decision: %s" % ("HOLD" if decide(res, cfg) else "send"))
        return 0
    r = scan_file(Path(args[0]), cfg, use_cache=False)
    for k, n in sorted(r["counts"].items()):
        _p("  %-45s x%d" % (LABELS[k], n))
    if r["unscannable"]:
        _p("  could not be read")
    _p("text classifier: %.0f%% private%s" % (100 * r["text_score"],
       (" (" + ", ".join(r["reasons"]) + ")") if r["reasons"] else ""))
    _p("decision for a file read: %s" % ("HOLD" if r["hold"] else "allow"))
    return 0


def cmd_eval() -> int:
    from . import train
    from .evalset import EVAL, EVAL_FRESH
    m = textmodel.load_active()
    cfg = store.load_config()
    th = cfg["text_threshold"]
    for name, data in (("tuning set", EVAL), ("fresh set", EVAL_FRESH)):
        rows = [(y, m.proba(t, train.kinds_of(t)), t) for y, t in data]
        tp = sum(1 for y, p, _ in rows if y == 1 and p >= th)
        fp = sum(1 for y, p, _ in rows if y == 0 and p >= th)
        npos = sum(1 for y, _, _ in rows if y == 1)
        _p("%-10s private caught %d/%d, false alarms %d/%d (threshold %.2f)"
           % (name, tp, npos, fp, len(rows) - npos, th))
        for y, p, t in rows:
            if (y == 1) != (p >= th):
                _p("   %s %.2f  %s" % ("MISSED" if y else "ALARM ", p, t[:80]))
    return 0


def cmd_model() -> int:
    m = textmodel.load_active()
    if not m:
        _p("no classifier found")
        return 1
    for k, v in m.info.items():
        _p("  %-15s %s" % (k, v))
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    if not argv or argv[0] in ("-h", "--help", "help"):
        _p(__doc__)
        return 0
    cmd, args = argv[0], argv[1:]
    if cmd == "status":
        return cmd_status()
    if cmd == "me":
        return cmd_me(args)
    if cmd == "scan":
        return cmd_scan(args)
    if cmd == "set" and len(args) == 2:
        store.set_config(args[0], args[1])
        _p("%s = %s" % (args[0], store.load_config()[args[0]]))
        return 0
    if cmd == "train":
        from . import train
        m = train.retrain()
        if "--quiet" not in args:
            _p("retrained with %d of your answers" % m.info.get("user_examples", 0))
            cmd_eval()
        return 0
    if cmd == "eval":
        return cmd_eval()
    if cmd == "model":
        return cmd_model()
    if cmd == "reset-model":
        p = store.home() / "text_model.bin"
        if p.exists():
            p.unlink()
        _p("using the shipped base model again (your answers stay in feedback.jsonl)")
        return 0
    if cmd == "build-base":  # developer: regenerate piigate/base_model.bin
        from . import train
        _p(train.build_base().info)
        return 0
    _p(__doc__)
    return 2
