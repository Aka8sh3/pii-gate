"""pii-gate tests: synthetic data only.  Run: py -3 -m unittest discover -s tests"""
import http.server
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_TMP = tempfile.mkdtemp(prefix="piigate_test_")
os.environ["PIIGATE_HOME"] = str(Path(_TMP) / "home")

from piigate import detect, store, textmodel, train  # noqa: E402
from piigate.detect import scan_text  # noqa: E402
from piigate.extract import extract  # noqa: E402
from piigate.scan import decide, scan_prompt  # noqa: E402
CFG = store.load_config()


# ---------------------------------------------------------------- generators

def make_iban(cc, bban):
    num = "".join(str(int(c, 36)) for c in bban + cc + "00")
    return "%s%02d%s" % (cc, 98 - int(num) % 97, bban)


def make_steuer_id(seed=1):
    rnd = random.Random(seed)
    while True:
        digits = rnd.sample("123456789", 1) + rnd.sample("0123456789", 8)
        digits.append(rnd.choice(digits[1:]))  # exactly one repeat
        d = "".join(digits)
        if detect.steuer_id_ok(d + "0") or True:
            product = 10
            for ch in d:
                s = (int(ch) + product) % 10 or 10
                product = (s * 2) % 11
            chk = (11 - product) % 10
            full = d + str(chk)
            if detect.steuer_id_ok(full):
                return full


def make_luhn(prefix, length):
    for last in range(10):
        n = prefix + "7" * (length - len(prefix) - 1) + str(last)
        if detect.luhn_ok(n):
            return n


def make_verhoeff(base11):
    for c in "0123456789":
        if detect.verhoeff_ok(base11 + c):
            return base11 + c


IBAN = make_iban("DE", "50010517" + "5407324931")
IBAN_SPACED = " ".join(IBAN[i:i + 4] for i in range(0, len(IBAN), 4))


def run_hook(event, payload, env_extra=None):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env.pop("CLAUDECODE", None)
    env.update(env_extra or {})
    p = subprocess.run([sys.executable, "-X", "utf8", "-m", "piigate", "hook", event],
                       input=json.dumps(payload).encode(), capture_output=True,
                       cwd=str(ROOT), env=env, timeout=60)
    out = p.stdout.decode("utf-8").strip()
    return p.returncode, (json.loads(out) if out else None), p.stderr.decode()


# ---------------------------------------------------------------- detectors

class Detectors(unittest.TestCase):
    def kinds(self, text, strong_only=False):
        return {f.kind for f in scan_text(text) if f.strong or not strong_only}

    def test_iban(self):
        self.assertIn("iban", self.kinds("Bitte an %s überweisen" % IBAN))
        self.assertIn("iban", self.kinds("IBAN: %s BIC COBADEFFXXX" % IBAN_SPACED))
        self.assertNotIn("iban", self.kinds("IBAN: " + IBAN[:-1] + str((int(IBAN[-1]) + 1) % 10)))
        self.assertNotIn("iban", self.kinds("example DE89370400440532013000"))

    def test_card(self):
        card = make_luhn("4532", 16)
        self.assertIn("card", self.kinds("card %s exp 12/27" % " ".join(card[i:i + 4] for i in range(0, 16, 4))))
        self.assertNotIn("card", self.kinds("test card 4111 1111 1111 1111"))
        self.assertNotIn("card", self.kinds("order number 1234567890123"))

    def test_dob(self):
        self.assertIn("dob", self.kinds("Max Muster, geb. 14.07.1993 in Ulm"))
        self.assertIn("dob", self.kinds("Date of birth: March 3, 1988"))
        self.assertNotIn("dob", self.kinds("Meeting on 14.07.2026 in Ulm"))

    def test_tax_id(self):
        tid = make_steuer_id()
        self.assertIn("tax_id", self.kinds("Steuer-ID: %s" % tid, True))
        self.assertNotIn("tax_id", self.kinds("part %s" % tid, True))

    def test_aadhaar(self):
        num = make_verhoeff("23456789012")
        self.assertIn("aadhaar", self.kinds("Aadhaar %s %s %s" % (num[:4], num[4:8], num[8:]), True))

    def test_svnr_kvnr_validators(self):
        # build an SV-Nr: area 12, dob 140793, letter M, serial 01, check computed
        base = "12140793M01"
        digits = base[:8] + "%02d" % (ord("M") - 64) + base[9:11]
        w = [2, 1, 2, 5, 7, 1, 2, 1, 2, 1, 2, 1]
        chk = sum(sum(divmod(int(c) * wi, 10)) for c, wi in zip(digits, w)) % 10
        self.assertTrue(detect.svnr_ok(base + str(chk)))
        self.assertIn("svnr", self.kinds("SV-Nummer 12 140793 M %s" % ("01" + str(chk))))
        self.assertFalse(detect.svnr_ok(base + str((chk + 1) % 10)))

    def test_secrets(self):
        self.assertIn("secret", self.kinds("key = sk-ant-" + "a1B2" * 8))
        self.assertIn("secret", self.kinds('password = "Tr0ub4dor&3x"'))
        self.assertNotIn("secret", self.kinds("password = os.environ['PW']"))
        self.assertNotIn("secret", self.kinds("password: str"))

    def test_strict_values(self):
        res, _ = scan_prompt("Ping support@company-tools.com about the build", ".", CFG)
        self.assertTrue(res.values)
        self.assertTrue(decide(res, CFG))  # strict: one e-mail is enough
        self.assertFalse(decide(res, dict(CFG, strict=False, text_threshold=0.99)))

    def test_classifier(self):
        hold, _ = scan_prompt("I was diagnosed with depression and my wife doesn't know.", ".", CFG)
        self.assertTrue(decide(hold, CFG))
        self.assertGreaterEqual(hold.text_score, CFG["text_threshold"])
        self.assertTrue(hold.text_reasons)
        ok, _ = scan_prompt("Explain dead time in a half bridge with SiC MOSFETs.", ".", CFG)
        self.assertFalse(decide(ok, CFG))

    def test_pasted_image(self):
        res, _ = scan_prompt("what is in this screenshot [Image #1]", ".", CFG)
        self.assertIn("pasted_image", res.kinds)
        self.assertTrue(decide(res, CFG))

    def test_redact(self):
        t = "Pay %s, mail a.b@gmail.com, geb. 01.02.1990" % IBAN
        r = detect.redact(t, scan_text(t))
        self.assertNotIn(IBAN, r)
        self.assertNotIn("a.b@gmail.com", r)
        self.assertNotIn("01.02.1990", r)
        self.assertIn("[IBAN_1]", r)


class AboutMe(unittest.TestCase):
    def test_hashed_match(self):
        a = store.AboutMe()
        a.clear()
        a.add("text", "Erika Beispiel", "my name")
        a.add("number", IBAN_SPACED, "my IBAN")
        a.add("date", "14.07.1993", "my birthday")
        a.add("phone", "+49 711 1234567", "my phone")
        raw = (store.home() / "about_me.json").read_text(encoding="utf-8")
        for secret in ("Erika", "Beispiel", IBAN, "1993", "1234567"):
            self.assertNotIn(secret, raw)
        a = store.AboutMe()
        hits = {lbl for _, _, lbl in a.match(
            "Hallo erika  BEISPIEL, Konto %s, born 1993-07-14, Tel 0711/1234567" % IBAN,
            detect.find_dates, detect.EMAIL_RE)}
        self.assertEqual(hits, {"my name", "my IBAN", "my birthday", "my phone"})
        self.assertTrue(any(f.kind == "about_me" for f in scan_text("Erika Beispiel", "prompt", a)))
        a.clear()


class Extraction(unittest.TestCase):
    def test_docx(self):
        p = Path(_TMP) / "letter.docx"
        with zipfile.ZipFile(p, "w") as z:
            z.writestr("word/document.xml",
                       '<w:document><w:body><w:p><w:r><w:t>IBAN </w:t></w:r><w:r><w:t>%s'
                       '</w:t></w:r></w:p></w:body></w:document>' % IBAN)
        text, status, _ = extract(p, CFG)
        self.assertEqual(status, "ok")
        self.assertIn(IBAN, text)

    def test_image_ocr(self):
        from PIL import Image, ImageDraw, ImageFont
        from piigate import ocr
        if not ocr.tesseract(CFG):
            self.skipTest("Tesseract not installed")
        im = Image.new("RGB", (1400, 300), "white")
        try:
            font = ImageFont.truetype("arial.ttf", 44)
        except OSError:
            font = ImageFont.load_default()
        d = ImageDraw.Draw(im)
        d.text((40, 60), "Kontoinhaber: E. Beispiel", fill="black", font=font)
        d.text((40, 150), "IBAN " + IBAN_SPACED, fill="black", font=font)
        p = Path(_TMP) / "shot.png"
        im.save(p)
        text, status, meta = extract(p, CFG)
        self.assertEqual(status, "ok")
        self.assertTrue(meta["ocr"])
        self.assertIn("iban", {f.kind for f in scan_text(text, "shot.png", ocr=True)})
        self.assertEqual(meta["faces"], 0)

    def test_id_card_words_on_image(self):
        kinds = {f.kind for f in scan_text("BUNDESREPUBLIK DEUTSCHLAND PERSONALAUSWEIS", "x.png", ocr=True)}
        self.assertIn("id_doc", kinds)

    def test_image_without_ocr_is_unscannable(self):
        p = Path(_TMP) / "blank.png"
        from PIL import Image
        Image.new("RGB", (50, 50), "white").save(p)
        _, status, _ = extract(p, dict(CFG, tesseract_cmd="", ocr=False, faces=False))
        self.assertEqual(status, "unscannable")


class Learning(unittest.TestCase):
    def test_feedback_retrains(self):
        p = store.home() / "feedback.jsonl"
        if p.exists():
            p.unlink()
        text = "Explain the sorting hat dataset for my wizard project"
        base = textmodel.load_active()
        v = textmodel.vectorize(textmodel.raw_features(text, []), base.idf)
        for _ in range(3):
            store.add_feedback(v, 1, "test")  # user says: this is private
        raw = (store.home() / "feedback.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("wizard", raw)  # only hashed vectors are stored
        before = base.proba(text)
        m = train.retrain()
        self.assertEqual(m.info["user_examples"], 3)
        self.assertGreater(m.proba(text), before)
        p.unlink()
        (store.home() / "text_model.bin").unlink()


# ---------------------------------------------------------------- hooks end to end

class FakeOllama(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"models": [{"name": "qwen2.5:7b"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.last = body
        self._send({"message": {"content": "LOCAL-ANSWER-OK"}})


class Hooks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = http.server.HTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        store.set_config("ollama_url", "http://127.0.0.1:%d" % cls.srv.server_port)
        cls.work = Path(_TMP) / "work"
        cls.work.mkdir(exist_ok=True)
        (cls.work / "payslip.txt").write_text("Gehaltsabrechnung\nIBAN %s\n" % IBAN, encoding="utf-8")
        (cls.work / "notes.txt").write_text("Buy milk. Fix the LTspice deck.\n", encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def prompt(self, text, sid="s1"):
        return run_hook("prompt", {"session_id": sid, "cwd": str(self.work),
                                   "hook_event_name": "UserPromptSubmit", "prompt": text})

    def test_clean_prompt_passes(self):
        rc, out, _ = self.prompt("Summarise @notes.txt please")
        self.assertEqual(rc, 0)
        self.assertIsNone(out)

    def test_block_then_allow(self):
        rc, out, _ = self.prompt("Check my transfer to %s" % IBAN, "s2")
        self.assertEqual(out["decision"], "block")
        self.assertIn("IBAN", out["reason"])
        self.assertNotIn(IBAN, out["reason"])  # masked even locally
        rc, out, _ = self.prompt("#allow", "s2")
        ctx = out["hookSpecificOutput"]["additionalContext"]
        self.assertIn(IBAN, ctx)

    def test_attachment_redact(self):
        rc, out, _ = self.prompt("What is my net pay? @payslip.txt", "s3")
        self.assertEqual(out["decision"], "block")
        self.assertIn("payslip.txt", out["reason"])
        rc, out, _ = self.prompt("#redact", "s3")
        ctx = out["hookSpecificOutput"]["additionalContext"]
        self.assertNotIn(IBAN, ctx)
        self.assertIn("[IBAN_1]", ctx)
        self.assertIn("Do not open the original", ctx)

    def test_redact_with_text_is_held(self):
        rc, out, _ = self.prompt("#redact my IBAN is %s" % IBAN, "s4")
        self.assertEqual(out["decision"], "block")
        rc, out, _ = self.prompt("#redact", "s4")
        self.assertNotIn(IBAN, out["hookSpecificOutput"]["additionalContext"])

    def test_local(self):
        rc, out, _ = self.prompt("Is %s a German IBAN?" % IBAN, "s5")
        rc, out, _ = self.prompt("#local", "s5")
        self.assertEqual(out["decision"], "block")
        self.assertIn("LOCAL-ANSWER-OK", out["reason"])
        self.assertIn(IBAN, FakeOllama.last["messages"][1]["content"])
        rc, out, _ = self.prompt("#allow", "s5")  # pending was consumed
        self.assertIn("no held prompt", out["reason"])

    def test_cancel(self):
        self.prompt("geb. 01.02.1990", "s6")
        rc, out, _ = self.prompt("#cancel", "s6")
        self.assertIn("deleted", out["reason"])

    def test_read_gate(self):
        f = str(self.work / "payslip.txt")
        base = {"session_id": "r1", "cwd": str(self.work), "hook_event_name": "PreToolUse",
                "tool_name": "Read", "tool_input": {"file_path": f}}
        rc, out, _ = run_hook("pretool", dict(base, permission_mode="default"))
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "ask")
        rc, out, _ = run_hook("pretool", dict(base, permission_mode="bypassPermissions"))
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertNotIn(IBAN, out["hookSpecificOutput"]["permissionDecisionReason"])
        self.prompt("#allow-file %s" % f, "r1")
        rc, out, _ = run_hook("pretool", dict(base, permission_mode="bypassPermissions"))
        self.assertIsNone(out)
        # clean file passes
        rc, out, _ = run_hook("pretool", dict(base, tool_input={"file_path": str(self.work / "notes.txt")}))
        self.assertIsNone(out)

    def test_data_dir_protected(self):
        held = store.home() / "pending" / "x.json"
        rc, out, _ = run_hook("pretool", {"tool_name": "Read", "tool_input": {"file_path": str(held)}})
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")
        rc, out, _ = run_hook("pretool", {"tool_name": "Bash", "tool_input": {"command": "cat ~/.piigate/pending/*"}})
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")


class Cli(unittest.TestCase):
    def run_cli(self, *args, stdin=b""):
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        p = subprocess.run([sys.executable, "-X", "utf8", "-m", "piigate", *args], input=stdin,
                           capture_output=True, cwd=str(ROOT), env=env, timeout=120)
        return p.returncode, p.stdout.decode("utf-8", "replace") + p.stderr.decode("utf-8", "replace")

    def test_commands(self):
        rc, out = self.run_cli("status")
        self.assertEqual(rc, 0, out)
        self.assertIn("text classifier", out)
        rc, out = self.run_cli("scan", "-", stdin=("IBAN " + IBAN).encode())
        self.assertEqual(rc, 0, out)
        self.assertIn("HOLD", out)
        rc, out = self.run_cli("eval")
        self.assertEqual(rc, 0, out)
        self.assertIn("fresh set", out)
        rc, out = self.run_cli("model")
        self.assertEqual(rc, 0, out)
        rc, out = self.run_cli("me", "add")  # must refuse without a terminal
        self.assertEqual(rc, 2, out)


class LocalAI(unittest.TestCase):
    def test_loopback_only(self):
        from piigate import local_ai
        with self.assertRaises(local_ai.LocalAIError):
            local_ai.models("http://10.1.2.3:11434")


if __name__ == "__main__":
    unittest.main()
