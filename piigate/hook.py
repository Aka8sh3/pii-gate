"""Claude Code hook entry points.

  prompt    UserPromptSubmit: scans the prompt and its @files (text, documents,
            OCR'd images, faces) before anything leaves the PC; handles
            #allow / #local / #redact / #notpii / #cancel / #allow-file.
  pretool   PreToolUse: scans files Claude wants to Read, and keeps Claude
            out of pii-gate's own data folder.

Output follows the Claude Code hook JSON contract on stdout.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from . import local_ai, store, textmodel
from .detect import LABELS, redact
from .scan import decide, scan_file, scan_prompt

CMD_RE = re.compile(r"^\s*#(allow-file|allow|notpii|local|redact|cancel)\b[ \t]*(.*)$",
                    re.S | re.I)
ASK_MODES = {"default", "acceptEdits", "plan"}
ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ output

def _emit(obj: dict) -> None:
    sys.stdout.buffer.write(json.dumps(obj, ensure_ascii=False).encode("utf-8"))
    sys.stdout.flush()


def _block(reason: str) -> None:
    # suppressOriginalPrompt: do not repeat the (personal) prompt under the message
    _emit({"decision": "block", "reason": reason,
           "hookSpecificOutput": {"hookEventName": "UserPromptSubmit",
                                  "suppressOriginalPrompt": True}})


def _context(text: str) -> None:
    _emit({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit",
                                  "additionalContext": text}})


def _pre(decision: str, reason: str) -> None:
    _emit({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                  "permissionDecision": decision,
                                  "permissionDecisionReason": reason}})


# ------------------------------------------------------------------ learning

def _learn(res, label: int) -> None:
    """Store the hashed feature vector of this prompt and retrain in the background."""
    m = textmodel.load_active()
    if m is None:
        return
    text = "\n".join(res.texts.values())
    v = textmodel.vectorize(textmodel.raw_features(text, res.kinds), m.idf)
    if not v:
        return
    store.add_feedback(v, label, "prompt")
    kw = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
          "stderr": subprocess.DEVNULL, "cwd": str(ROOT), "close_fds": True}
    if os.name == "nt":
        kw["creationflags"] = 0x00000008 | 0x00000200 | 0x08000000  # detached, new group, no window
    else:
        kw["start_new_session"] = True
    try:
        subprocess.Popen([sys.executable, "-X", "utf8", "-m", "piigate", "train", "--quiet"], **kw)
    except OSError:
        pass


# ------------------------------------------------------------------ prompt

def _menu(res, cfg) -> str:
    pasted = any(f.kind == "pasted_image" for f in res.findings)
    lines = ["\U0001F512 pii-gate held this prompt on your PC — nothing was sent.", ""]
    found = res.summary_lines()
    if found:
        lines += ["Found:"] + found
    if res.text_score >= cfg["text_threshold"] or res.text_reasons:
        lines.append("  • Text classifier: %.0f%% private%s" % (
            100 * res.text_score,
            (" — because of: " + ", ".join("“%s”" % r for r in res.text_reasons[:4]))
            if res.text_reasons else ""))
    for n in res.notes:
        lines.append("  • note: " + n)
    if pasted:
        lines += ["", "Pasted images never reach pii-gate (Claude Code gives hooks only the text),",
                  "so they cannot be checked. To have one scanned (OCR + faces), save it and attach",
                  "it as @path\\to\\image.png instead. To send it unchecked, paste it again and start",
                  "the prompt with #allow."]
    lines += ["", "Type one of these (the keyword alone is enough; the prompt is kept "
              "locally for %d min):" % cfg["pending_minutes"],
              "  #local   → answer with your local AI (%s); nothing leaves the PC"
              % cfg["local_model"],
              "  #redact  → send to Claude with personal values replaced by placeholders",
              "  #allow   → send to Claude unchanged"]
    if not res.strong:
        lines.append("  #notpii  → send unchanged and teach pii-gate this was a false alarm")
    lines.append("  #cancel  → forget it")
    return "\n".join(lines)


def _paths_from(rest: str, cwd: str) -> list[Path]:
    out = []
    for m in re.finditer(r'"([^"]+)"|(\S+)', rest):
        p = Path((m.group(1) or m.group(2)).lstrip("@"))
        if not p.is_absolute():
            p = Path(cwd or ".") / p
        if p.is_file():
            out.append(p.resolve())
    return out


def on_prompt(data: dict) -> None:
    cfg = store.load_config()
    sid = data.get("session_id", "")
    cwd = data.get("cwd", "")
    prompt = data.get("prompt", "") or ""
    store.prune_pending(cfg["pending_minutes"])

    m = CMD_RE.match(prompt)
    if not m:
        res, files = scan_prompt(prompt, cwd, cfg)
        if decide(res, cfg):
            store.save_pending(sid, {"prompt": prompt, "files": [str(f) for f in files],
                                     "cwd": cwd})
            _block(_menu(res, cfg))
        return  # clean: pass through silently

    cmd, rest = m.group(1).lower(), m.group(2).strip()

    if cmd == "cancel":
        store.clear_pending(sid)
        _block("pii-gate: the held prompt was deleted. Nothing was sent.")
        return

    if cmd == "allow-file":
        paths = _paths_from(rest, cwd)
        if not paths:
            _block("pii-gate: no existing file found in %r. Usage: #allow-file <path>" % rest)
            return
        store.allow_files(sid, paths)
        _context("pii-gate: the user approved sending these files to Claude for this "
                 "session after a personal-data warning. You may read them now: "
                 + "; ".join(str(p) for p in paths))
        return

    pending = None if rest else store.load_pending(sid, cfg["pending_minutes"])
    if not rest and not pending:
        _block("pii-gate: there is no held prompt (they expire after %d min). "
               "Type the keyword followed by your request, e.g. #local <question>."
               % cfg["pending_minutes"])
        return
    text = rest or pending["prompt"]
    pcwd = cwd if rest else pending.get("cwd", cwd)

    if cmd == "allow" and rest:
        # sent as typed (images pasted with it go along); just approve its files
        from .scan import attachments_in
        store.allow_files(sid, attachments_in(rest, pcwd))
        _context("pii-gate: the user approved sending this prompt unchanged.")
        return

    res, files = scan_prompt(text, pcwd, cfg)

    if cmd in ("allow", "notpii"):
        store.allow_files(sid, files)
        store.clear_pending(sid)
        if cmd == "notpii" and not res.strong:
            _learn(res, 0)
        note = "pii-gate: the user reviewed a personal-data warning and approved sending this unchanged."
        _context(note if rest else
                 note + " The user's actual request (held back a moment ago) is:\n\n" + text)
        return

    if cmd == "redact":
        if rest:
            # the typed text itself would reach Claude unredacted: hold it first
            store.save_pending(sid, {"prompt": rest, "files": [str(f) for f in files], "cwd": pcwd})
            _block("pii-gate: prompt held. Type #redact on its own to send the redacted version.")
            return
        store.clear_pending(sid)
        by_src: dict[str, list] = {}
        for f in res.findings:
            by_src.setdefault(f.source, []).append(f)
        red_prompt = redact(res.texts["prompt"], by_src.get("prompt", []))
        parts = ["pii-gate: the user's request was held back because it contained personal "
                 "data. Below is the same request with personal values replaced by "
                 "placeholders such as [IBAN_1]. Work with the placeholders; do not ask "
                 "for the real values.", "", "REQUEST:", red_prompt]
        for p in files:
            if p.name in res.texts:
                body = redact(res.texts[p.name], by_src.get(p.name, []))
                parts += ["", "===== redacted copy of %s =====" % p.name,
                          body[:int(cfg["local_max_chars"])]]
        if files:
            parts += ["", "Do not open the original files (%s); use the redacted copies above. "
                      "Pictures and faces in them are not included."
                      % ", ".join(p.name for p in files)]
        if res.text_score >= cfg["text_threshold"]:
            parts += ["", "Note: the topic itself was rated private (health, money, family ...); "
                      "placeholders only hide names, numbers and contact details."]
        _context("\n".join(parts))
        return

    if cmd == "local":
        _learn(res, 1)
        atts = [(p.name, res.texts[p.name]) for p in files if p.name in res.texts]
        try:
            used, ans = local_ai.answer(res.texts["prompt"], atts, cfg)
        except local_ai.LocalAIError as exc:
            if rest:  # keep it for a retry with the bare keyword
                store.save_pending(sid, {"prompt": rest, "files": [str(f) for f in files],
                                         "cwd": pcwd})
            _block("pii-gate: the local AI could not answer: %s\nYour prompt is still held; "
                   "fix that and type #local again, or #cancel." % exc)
            return
        store.clear_pending(sid)
        saved = store.save_answer("# Local answer (%s)\n\n## Request\n\n%s\n\n## Answer\n\n%s\n"
                                  % (used, res.texts["prompt"], ans))
        _block("\U0001F512 Answered on your PC by %s — nothing was sent to Claude.\n"
               "────────\n%s\n"
               "────────\nSaved: %s" % (used, ans, saved))
        return


# ------------------------------------------------------------------ pre tool

def _under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def _ignored(path: Path, cfg: dict) -> bool:
    try:
        rp = path.resolve()
    except OSError:
        return False
    for parent in list(rp.parents)[:10]:
        if (parent / "PIIGATE_REPO").exists():
            return True
    for ig in cfg.get("read_ignore") or []:
        if _under(rp, Path(ig)):
            return True
    return False


def on_pretool(data: dict) -> None:
    cfg = store.load_config()
    tool = data.get("tool_name", "")
    ti = data.get("tool_input") or {}
    home = store.home()
    home_s = str(home.resolve()).lower().replace("\\", "/")

    # keep Claude out of pii-gate's own data (held prompts, local answers)
    if tool == "Bash":
        cmd = (ti.get("command") or "").lower().replace("\\", "/")
        if ".piigate" in cmd or home_s in cmd:
            _pre("deny", "pii-gate: its data folder holds the user's private prompts and "
                         "answers; Claude must not access it.")
        return
    if tool in ("Grep", "Glob"):
        for key in ("path", "pattern", "glob"):
            v = str(ti.get(key) or "").lower().replace("\\", "/")
            if ".piigate" in v or home_s in v:
                _pre("deny", "pii-gate: its data folder is off-limits to Claude.")
                return
        return
    if tool != "Read":
        return

    fp = ti.get("file_path") or ""
    if not fp:
        return
    path = Path(fp)
    if _under(path, home):
        _pre("deny", "pii-gate: its data folder is off-limits to Claude.")
        return
    action = cfg["read_action"]
    if action == "off" or not path.is_file() or _ignored(path, cfg):
        return
    sid = data.get("session_id", "")
    if store.is_allowed(sid, path):
        return

    r = scan_file(path, cfg)
    if not r["hold"]:
        return

    if action == "auto":
        action = "ask" if data.get("permission_mode", "default") in ASK_MODES else "deny"
    parts = ["%s ×%d" % (LABELS[k], n) for k, n in r["counts"].items()
             if k in r["strong"] or (cfg["strict_reads"] and k in cfg["read_value_kinds"])]
    if r["unscannable"]:
        parts.append("could not be read (image/scan without OCR)")
    if r["text_score"] >= cfg["read_text_threshold"]:
        parts.append("text rated %.0f%% private" % (100 * r["text_score"]))
    what = ", ".join(parts) or "personal data"

    if action == "ask":
        shown = "; ".join("%s %s" % (LABELS[k], v) for k, v in r["masked"][:4])
        _pre("ask", "pii-gate: %s contains personal data (%s)%s. Allowing sends its contents "
                    "to the cloud." % (path.name, what, (": " + shown) if shown else ""))
    else:
        _pre("deny", "pii-gate: %s contains personal data (%s), so it was not read and "
                     "nothing was sent. Tell the user. If they still want you to read it, "
                     "they type:  #allow-file %s   - or they can ask the local AI instead:  "
                     "#local <question> @%s" % (path.name, what, path, path))


# ------------------------------------------------------------------ main

def main(argv: list[str]) -> int:
    event = argv[1] if len(argv) > 1 else ""
    raw = sys.stdin.buffer.read().decode("utf-8", "replace")
    try:
        data = json.loads(raw or "{}")
    except ValueError:  # cannot tell what this is: fail closed
        if event == "prompt":
            _block("pii-gate could not read the hook input, so the prompt was held. Try again.")
        elif event == "pretool":
            _pre("ask", "pii-gate could not read the hook input; it could not check this call.")
        return 0
    try:
        if event == "prompt":
            on_prompt(data)
        elif event == "pretool":
            on_pretool(data)
        return 0
    except Exception as exc:  # fail closed, but leave a way out
        msg = "pii-gate internal error (%s: %s)." % (type(exc).__name__, exc)
        if event == "prompt":
            prompt = data.get("prompt", "")
            if re.match(r"^\s*#allow\b", prompt or "", re.I):
                return 0
            try:
                store.save_pending(data.get("session_id", ""), {"prompt": prompt, "files": [],
                                                                 "cwd": data.get("cwd", "")})
            except Exception:
                pass
            _block(msg + " The prompt was held. Type #allow to send it anyway, or "
                         "disable the plugin with /plugin.")
        else:
            _pre("ask", msg + " Could not check this file for personal data.")
        return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
