"""Answer a prompt with the local Ollama model.  Loopback only, by design."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from urllib.parse import urlparse

LOOPBACK = {"127.0.0.1", "localhost", "::1"}

SYSTEM = ("You are a helpful assistant running entirely on the user's own PC. "
          "The request may contain personal data; that is expected and fine here. "
          "Answer the request directly and concisely. Attached file contents follow "
          "the request between ===== markers.")


class LocalAIError(RuntimeError):
    pass


def _check(url: str) -> str:
    host = urlparse(url).hostname or ""
    if host not in LOOPBACK:
        raise LocalAIError("ollama_url must point to this PC (127.0.0.1); got %r" % host)
    return url.rstrip("/")


def models(url: str, timeout: float = 3.0) -> list[str]:
    base = _check(url)
    try:
        with urllib.request.urlopen(base + "/api/tags", timeout=timeout) as r:
            return [m["name"] for m in json.load(r).get("models", [])]
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise LocalAIError("Ollama is not reachable at %s (%s). Start it with: ollama serve"
                           % (base, exc)) from exc


def pick_model(cfg: dict) -> str:
    have = models(cfg["ollama_url"])
    want = cfg["local_model"]
    if want in have:
        return want
    for m in have:
        if m.split(":")[0] == want.split(":")[0]:
            return m
    if have:
        return have[0]
    raise LocalAIError("no local model installed; run: ollama pull %s" % want)


def answer(prompt: str, attachments: list[tuple[str, str]], cfg: dict) -> tuple[str, str]:
    base = _check(cfg["ollama_url"])
    model = pick_model(cfg)
    budget = int(cfg["local_max_chars"])
    parts = [prompt]
    for name, text in attachments:
        if budget <= 0:
            break
        chunk = text[:budget]
        budget -= len(chunk)
        parts.append("===== %s =====\n%s" % (name, chunk))
    body = json.dumps({
        "model": model, "stream": False,
        "options": {"num_ctx": 16384, "temperature": 0.3},
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": "\n\n".join(parts)}],
    }).encode()
    req = urllib.request.Request(base + "/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=float(cfg["local_timeout_s"])) as r:
            out = json.load(r)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise LocalAIError("local model call failed: %s" % exc) from exc
    return model, (out.get("message") or {}).get("content", "").strip()
