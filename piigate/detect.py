"""Personal-data detectors.

Strong detectors use check digits or a context word, so a hit is almost
always real and always blocks.  Soft detectors (e-mail, phone, address,
health/finance words ...) only feed the learned risk score in model.py.
Everything runs locally with the standard library.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------- findings


@dataclass
class Finding:
    kind: str
    strong: bool
    start: int
    end: int
    masked: str
    source: str = "prompt"
    redact: bool = True  # topic words are counted but not redacted


LABELS = {
    # strong
    "iban": "IBAN (bank account)",
    "card": "Credit/debit card number",
    "tax_id": "Tax ID (Steuer-ID)",
    "svnr": "Social-insurance number (SV-Nr.)",
    "kvnr": "Health-insurance number",
    "ssn": "US social-security number",
    "pan": "Indian PAN",
    "aadhaar": "Aadhaar number",
    "id_doc": "Passport / ID-card number",
    "dob": "Date of birth",
    "secret": "Password / API key / private key",
    "about_me": "Your own details (about-me list)",
    "face": "Face / photo of a person",
    "pasted_image": "Pasted image (pii-gate cannot see it)",
    # soft
    "email": "E-mail address",
    "email_private": "Private e-mail address",
    "phone": "Phone number",
    "address": "Street address",
    "postcode_city": "Postcode + city",
    "person": "Person name (with title)",
    "health": "Health / medical topic",
    "finance": "Salary / bank / tax topic",
    "bic": "BIC / SWIFT code",
    "id_number": "ID-like number (valid check digit)",
    "personal_doc": "Personal document (CV, visa, registration ...)",
    "unscannable": "Attachment that could not be read",
}

STRONG_KINDS = ["iban", "card", "tax_id", "svnr", "kvnr", "ssn", "pan",
                "aadhaar", "id_doc", "dob", "secret", "about_me", "face", "pasted_image"]
# soft kinds that are concrete personal VALUES (strict mode holds on any of them);
# health / finance / personal_doc are topic words and only feed the classifier
VALUE_KINDS = ["email", "email_private", "phone", "address", "postcode_city",
               "person", "bic", "id_number"]
SOFT_KINDS = ["email", "email_private", "phone", "address", "postcode_city",
              "person", "health", "finance", "bic", "id_number",
              "personal_doc", "unscannable"]

# ---------------------------------------------------------------- masking


def mask(value: str, keep_start: int = 2, keep_end: int = 2) -> str:
    out, alnum_idx = [], 0
    n = sum(ch.isalnum() for ch in value)
    for ch in value:
        if ch.isalnum():
            if alnum_idx < keep_start or alnum_idx >= n - keep_end:
                out.append(ch)
            else:
                out.append("•")
            alnum_idx += 1
        else:
            out.append(ch)
    return "".join(out)


def mask_email(value: str) -> str:
    local, _, dom = value.partition("@")
    return (local[:1] + "•••@" + dom) if dom else mask(value)


def mask_words(value: str) -> str:
    return " ".join((w[:1] + "•" * (len(w) - 1)) if len(w) > 1 else w
                    for w in value.split())

# ---------------------------------------------------------------- helpers


def _near(text: str, start: int, end: int, pattern: re.Pattern,
          before: int = 60, after: int = 25) -> bool:
    return bool(pattern.search(text[max(0, start - before):end + after]))


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def _alnum_upper(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", s).upper()

# ---------------------------------------------------------------- IBAN

IBAN_LEN = {"AD": 24, "AZ": 28, "BA": 20, "BH": 22, "BR": 29, "CR": 22, "DO": 28, "EG": 29,
            "GE": 22, "GI": 23, "IL": 23, "JO": 30, "KW": 30, "KZ": 20, "LB": 28,
            "MD": 24, "ME": 22, "MK": 19, "MU": 30, "PK": 24, "PS": 29, "RS": 22,
            "TN": 24, "UA": 29, "XK": 20, "GL": 18, "FO": 18, "AT": 20, "BE": 16, "BG": 22, "CH": 21, "CY": 28,
            "CZ": 24, "DE": 22, "DK": 18, "EE": 20, "ES": 24, "FI": 18,
            "FR": 27, "GB": 22, "GR": 27, "HR": 21, "HU": 28, "IE": 22,
            "IS": 26, "IT": 27, "LI": 21, "LT": 20, "LU": 20, "LV": 21,
            "MC": 27, "MT": 31, "NL": 18, "NO": 15, "PL": 28, "PT": 25,
            "RO": 24, "SE": 24, "SI": 19, "SK": 24, "SM": 27, "AE": 23,
            "SA": 24, "TR": 26, "QA": 29}

# Well-known documentation examples: never count them.
EXAMPLE_IBANS = {"DE89370400440532013000", "GB82WEST12345698765432",
                 "GB29NWBK60161331926819", "FR1420041010050500013M02606",
                 "NL91ABNA0417164300", "CH9300762011623852957",
                 "AT611904300234573201", "BE68539007547034"}
EXAMPLE_CARDS = {"4111111111111111", "5555555555554444", "4242424242424242",
                 "378282246310005", "4012888888881881", "5105105105105100",
                 "371449635398431", "6011111111111117", "4000056655665556"}

IBAN_RE = re.compile(r"\b([A-Za-z]{2}\d{2}(?:[ \-]?[A-Za-z0-9]){10,32})")


def iban_valid(s: str) -> bool:
    s = s.upper()
    if len(s) < 15 or len(s) > 34 or not s[:2].isalpha() or not s[2:4].isdigit():
        return False
    r = s[4:] + s[:4]
    num = "".join(str(int(c, 36)) for c in r)
    return int(num) % 97 == 1


def _find_iban(text: str):
    for m in IBAN_RE.finditer(text):
        raw = m.group(1)
        norm = _alnum_upper(raw)
        L = IBAN_LEN.get(norm[:2])
        if not L or len(norm) < L or not iban_valid(norm[:L]):
            continue  # unknown country or wrong length: part numbers, hashes ...
        if L < len(norm) and norm[L:L + 1].isdigit() and raw.replace(" ", "").isalnum():
            continue  # longer unbroken token: not an IBAN followed by text
        iban = norm[:L]
        if iban in EXAMPLE_IBANS:
            continue
        cnt, end = 0, m.start(1)
        for i, ch in enumerate(raw):
            if ch.isalnum():
                cnt += 1
            if cnt == L:
                end = m.start(1) + i + 1
                break
        yield m.start(1), end, iban

# ---------------------------------------------------------------- cards

CARD_GROUPED = re.compile(r"(?<![\d\w])(?:\d{4}([ \-])\d{4}\1\d{4}\1\d{4}(?:\1\d{1,3})?|\d{4}([ \-])\d{6}\2\d{5})(?![\d\w])")
CARD_PLAIN = re.compile(r"(?<![\d\w.])\d{13,19}(?![\d\w.])")
CTX_CARD = re.compile(r"card|karte|visa|master|amex|maestro|\bcc\b|cvv|cvc|expir|ablauf|gültig bis", re.I)


def luhn_ok(num: str) -> bool:
    total, alt = 0, False
    for ch in reversed(num):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def _card_prefix_ok(n: str) -> bool:
    return (n[0] == "4" or n[:2] in {"51", "52", "53", "54", "55", "34", "37",
                                     "36", "38", "65", "62"}
            or n[:4] == "6011" or (2221 <= int(n[:4]) <= 2720)
            or (3528 <= int(n[:4]) <= 3589))

# ---------------------------------------------------------------- national IDs


def steuer_id_ok(d: str) -> bool:
    if len(d) != 11 or d[0] == "0":
        return False
    # first 10 digits: exactly one digit repeats (2 or 3 times), the rest are unique
    counts = [d[:10].count(c) for c in set(d[:10])]
    if max(counts) not in (2, 3) or sum(1 for c in counts if c > 1) != 1:
        return False
    product = 10
    for ch in d[:10]:
        s = (int(ch) + product) % 10
        if s == 0:
            s = 10
        product = (s * 2) % 11
    check = 11 - product
    if check == 10:
        check = 0
    return check == int(d[10])


def svnr_ok(s: str) -> bool:
    s = _alnum_upper(s)
    if len(s) != 12 or not s[8].isalpha():
        return False
    dd, mm = int(s[2:4]), int(s[4:6])
    if not (1 <= dd <= 31 or 51 <= dd <= 81) or not 1 <= mm <= 12:
        return False
    digits = s[:8] + "%02d" % (ord(s[8]) - 64) + s[9:11]
    w = [2, 1, 2, 5, 7, 1, 2, 1, 2, 1, 2, 1]
    total = sum(sum(divmod(int(c) * wi, 10)) for c, wi in zip(digits, w))
    return total % 10 == int(s[11])


def kvnr_ok(s: str) -> bool:
    s = s.upper()
    if len(s) != 10 or not s[0].isalpha() or not s[1:].isdigit():
        return False
    digits = "%02d" % (ord(s[0]) - 64) + s[1:9]
    total = 0
    for i, c in enumerate(digits):
        p = int(c) * (1 if i % 2 == 0 else 2)
        total += p // 10 + p % 10
    return total % 10 == int(s[9])


_V_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
        [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
        [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
        [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
        [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_V_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
        [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
        [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
        [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def verhoeff_ok(num: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _V_D[c][_V_P[i % 8][int(ch)]]
    return c == 0

# ---------------------------------------------------------------- dates

_MONTHS = {
    "jan": 1, "januar": 1, "january": 1, "feb": 2, "februar": 2, "february": 2,
    "mär": 3, "märz": 3, "mar": 3, "march": 3, "maerz": 3, "apr": 4, "april": 4,
    "mai": 5, "may": 5, "jun": 6, "juni": 6, "june": 6, "jul": 7, "juli": 7,
    "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "okt": 10, "oct": 10, "oktober": 10, "october": 10, "nov": 11,
    "november": 11, "dez": 12, "dec": 12, "dezember": 12, "december": 12}
_MON_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))

DATE_DMY = re.compile(r"(?<![\d.])(\d{1,2})[./-](\d{1,2})[./-](\d{4}|\d{2})(?![\d])")
DATE_YMD = re.compile(r"(?<![\d])(\d{4})-(\d{2})-(\d{2})(?![\d])")
DATE_DMONY = re.compile(r"\b(\d{1,2})\.?\s+(" + _MON_ALT + r")\.?\s+(\d{4})\b", re.I)
DATE_MONDY = re.compile(r"\b(" + _MON_ALT + r")\.?\s+(\d{1,2}),?\s+(\d{4})\b", re.I)


def _mk_date(y: int, m: int, d: int):
    if y < 100:
        y += 1900 if y > 30 else 2000
    if 1900 <= y <= 2035 and 1 <= m <= 12 and 1 <= d <= 31:
        return "%04d%02d%02d" % (y, m, d)
    return None


def find_dates(text: str):
    """Yield (start, end, 'YYYYMMDD')."""
    for m in DATE_DMY.finditer(text):
        v = _mk_date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        if v:
            yield m.start(), m.end(), v
    for m in DATE_YMD.finditer(text):
        v = _mk_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if v:
            yield m.start(), m.end(), v
    for m in DATE_DMONY.finditer(text):
        v = _mk_date(int(m.group(3)), _MONTHS[m.group(2).lower()], int(m.group(1)))
        if v:
            yield m.start(), m.end(), v
    for m in DATE_MONDY.finditer(text):
        v = _mk_date(int(m.group(3)), _MONTHS[m.group(1).lower()], int(m.group(2)))
        if v:
            yield m.start(), m.end(), v

# ---------------------------------------------------------------- context words

CTX_DOB = re.compile(r"geboren|\bgeb\.|geburtsdatum|geburtstag|date of birth|"
                     r"birth\s?date|birthday|\bdob\b|d\.o\.b|\bborn\b", re.I)
CTX_TAX = re.compile(r"steuer|\btax\b|\btin\b|identifikationsnummer|\bidnr|"
                     r"\bid-nr|tax id", re.I)
CTX_KV = re.compile(r"versicherten|kvnr|krankenkasse|krankenversicherung|"
                    r"health insurance|insurance (no|number)", re.I)
CTX_SSN = re.compile(r"\bssn\b|social security", re.I)
CTX_PAN = re.compile(r"\bpan\b|income tax|permanent account", re.I)
CTX_AADHAAR = re.compile(r"aadhaa?r|uidai|आधार", re.I)
CTX_BIC = re.compile(r"\bbic\b|swift", re.I)
CTX_PHONE = re.compile(r"\b(tel|telefon|phone|mobil|mobile|handy|fax|ph|cell)\b", re.I)

# ---------------------------------------------------------------- regexes

# keyword (any case) directly followed by the number (UPPERCASE letters/digits),
# optionally with "no./nr./number:" in between
ID_DOC_RE = re.compile(
    r"(?i:\b(reisepass|passport|pass-?nr|personalausweis|ausweis-?nr|ausweisnummer|"
    r"id[- ]card|identity card|document no))"
    r"\s*(?:(?i:no|nr|number|nummer|num)\.?|#)?\s*[:.]?\s*([A-Z0-9]{8,10})\b")
MRZ_RE = re.compile(r"\b[A-Z0-9<]{30,44}\b")
SECRET_RES = [
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP |ENCRYPTED )?PRIVATE KEY-----"),
    re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b"),
]
PASSWORD_RE = re.compile(
    r"\b(password|passwort|kennwort|passwd|pwd|passcode)\b\s*[:=]\s*"
    r"['\"]?([^\s'\",;]{4,})", re.I)
PW_PLACEHOLDER = re.compile(
    r"^([{%$`(\[<]|.*[{}]|[A-Z_]{4,}$|[a-z_]+\.[a-z_]+|"
    r"none|null|nil|true|false|str|string|text|xxx+|\*+|<.*>|\$\{?.*|"
    r"os\.|env|getenv|input|getpass|self\.|config|settings|args|password|"
    r"passwort|undefined|required|optional|example|changeme|your_?password)",
    re.I)

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
EMAIL_IGNORE = re.compile(r"@(example\.(com|org|net)|test\.(com|de)|"
                          r"users\.noreply\.github\.com|localhost)$", re.I)
PRIVATE_DOMAINS = {"gmail.com", "googlemail.com", "gmx.de", "gmx.net", "gmx.at",
                   "web.de", "yahoo.com", "yahoo.de", "yahoo.co.in", "outlook.com",
                   "outlook.de", "hotmail.com", "hotmail.de", "live.com", "icloud.com",
                   "me.com", "t-online.de", "freenet.de", "posteo.de", "mailbox.org",
                   "proton.me", "protonmail.com", "aol.com", "rediffmail.com"}
PHONE_INTL = re.compile(r"(?<![\w+$#])(?:\+|00)[1-9]\d{0,2}[\s./-]?(?:\(0\)[\s./-]?)?"
                        r"\(?\d{1,5}\)?(?:[\s./-]?\d{2,}){1,4}(?![\d])")
PHONE_CTX = re.compile(r"\b(?:tel|telefon|phone|mobil|mobile|handy|fax|ph|cell)\b"
                       r"\.?\s*(?:nr\.?|no\.?)?\s*[:.]?\s*(\+?[\d(][\d\s()./-]{6,20}\d)", re.I)
_UC = "A-ZÄÖÜ"
_LC = "a-zäöüß"
STREET_DE = re.compile(
    rf"\b[{_UC}][{_LC}]+(?:-[{_UC}]?[{_LC}]+)*"
    rf"(?:straße|strasse|str\.|weg|allee|platz|gasse|ring|damm|chaussee|ufer|steig|pfad)"
    rf"\s+[1-9]\d{{0,3}}\s?[a-zA-Z]?\b")
STREET_DE2 = re.compile(
    rf"\b[{_UC}][{_LC}]+\s(?:Straße|Strasse|Str\.|Weg|Allee|Platz|Gasse)\s+[1-9]\d{{0,3}}[a-z]?\b")
STREET_EN = re.compile(
    r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s){1,3}(?:Street|St\.|Road|Rd\.|Avenue|Ave\.|Lane|"
    r"Ln\.|Drive|Dr\.|Boulevard|Blvd\.|Way|Court|Ct\.)")
STREET_IN = re.compile(
    r"\b(?:\d{1,4}(?:st|nd|rd|th)\s+(?:Main|Cross)(?:\s+Road)?|[A-Z][a-z]+\s(?:Nagar|Colony))\b")
NOT_CITY = {"Then", "Else", "Do", "Begin", "End", "And", "Or", "For", "If", "Of", "To",
            "Items", "Bytes", "Pixels", "Rows", "Points", "Samples", "Steps", "Units",
            "Euro", "Euros", "Dollar", "Hz", "Ms", "Mils", "Div", "Mod", "Not", "Until",
            "While", "Return", "None", "True", "False", "Records", "Files", "Lines"}
POSTCODE_CITY = re.compile(rf"\b(?:D-)?\d{{5}}\s+[{_UC}][{_LC}]{{2,}}(?:[\s-][{_UC}][{_LC}]+)?\b")
PERSON_RE = re.compile(
    rf"\b(?:Herr|Frau|Hr\.|Fr\.|Mr\.?|Mrs\.?|Ms\.?|Shri|Smt\.?)\s+"
    rf"(?:Dr\.\s+)?[{_UC}][{_LC}]+(?:\s+[{_UC}][{_LC}]+)?")
BIC_RE = re.compile(r"\b[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?\b")
STEUER_RE = re.compile(r"(?<!\d)(\d{2}\s?\d{3}\s?\d{3}\s?\d{3})(?!\d)")
SVNR_RE = re.compile(r"(?<![\w])(\d{2}\s?\d{6}\s?[A-Z]\s?\d{3})(?![\w])")
KVNR_RE = re.compile(r"\b([A-Z]\d{9})\b")
SSN_RE = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
PAN_RE = re.compile(r"\b[A-Z]{3}[ABCFGHLJPTK][A-Z]\d{4}[A-Z]\b")
AADHAAR_RE = re.compile(r"(?<!\d)([2-9]\d{3}\s?\d{4}\s?\d{4})(?!\d)")

# words printed on identity documents: in OCR text of an image they mean "ID card"
ID_DOC_WORDS = re.compile(
    r"personalausweis|reisepass|identity card|passport|passeport|fuehrerschein|führerschein|"
    r"driving licen[cs]e|aufenthaltstitel|residence permit|government of india|aadhaa?r|"
    r"permanent account number|bundesrepublik deutschland|nationality|staatsangeh", re.I)
PASTED_IMAGE_RE = re.compile(r"\[Image #\d+\]")

HEALTH_RE = re.compile(
    r"\b(diagnos\w*|krankmeldung|arbeitsunfähig\w*|au-bescheinigung|arztbrief|"
    r"befund\w*|rezept|prescription|medical record|krankheit|medikament\w*|"
    r"medication|blutdruck|laborwert\w*|krankenkasse|health insurance|"
    r"behinderung|disability|schwanger\w*|pregnan\w*|depression|allergie|"
    r"allergy|impfung|vaccination|sick note|sick leave|therapeut\w*)\b", re.I)
FINANCE_RE = re.compile(
    r"\b(gehalt\w*|lohnabrechnung|gehaltsabrechnung|entgeltabrechnung|payslip|"
    r"pay slip|salary|kontoauszug|bank statement|steuerbescheid|"
    r"steuererklärung|tax return|schufa|kreditkarte|credit card|darlehen|"
    r"mortgage|hypothek|kontostand|account balance|lohnsteuer|"
    r"bruttogehalt|nettogehalt|net salary|gross salary)\b", re.I)
PERSONAL_DOC_RE = re.compile(
    r"\b(lebenslauf|curriculum vitae|personalakte|aufenthaltstitel|"
    r"residence permit|meldebescheinigung|wohnsitzanmeldung|visa application|"
    r"visum|geburtsurkunde|birth certificate|heiratsurkunde|marriage certificate|"
    r"arbeitszeugnis|kündigung|mietvertrag|rental agreement)\b", re.I)

# ---------------------------------------------------------------- main scan


def scan_text(text: str, source: str = "prompt", about_me=None,
              ocr: bool = False) -> list[Finding]:
    """Return findings for one text.  about_me: store.AboutMe or None.
    ocr=True: the text came from an image, so ID-document wording counts."""
    found: list[Finding] = []
    taken: list[tuple[int, int]] = []  # spans of strong numeric hits

    def overlaps(s, e):
        return any(s < te and ts < e for ts, te in taken)

    def add(kind, s, e, masked, strong, redact=True):
        found.append(Finding(kind, strong, s, e, masked, source, redact))
        if strong:
            taken.append((s, e))

    # secrets
    for rx in SECRET_RES:
        for m in rx.finditer(text):
            add("secret", m.start(), m.end(), mask(m.group(0), 4, 0), True)
    for m in PASSWORD_RE.finditer(text):
        val = m.group(2)
        if not PW_PLACEHOLDER.match(val) and not overlaps(m.start(2), m.end(2)):
            add("secret", m.start(2), m.end(2), m.group(1) + "=" + "•" * 6, True)

    # IBAN before cards (IBAN digits look like card numbers)
    for s, e, iban in _find_iban(text):
        add("iban", s, e, mask(iban, 4, 4), True)

    for rx in (CARD_GROUPED, CARD_PLAIN):
        for m in rx.finditer(text):
            n = _digits(m.group(0))
            if rx is CARD_PLAIN and not _near(text, m.start(), m.end(), CTX_CARD, 40, 10):
                continue
            if (13 <= len(n) <= 19 and len(set(n)) > 2 and n not in EXAMPLE_CARDS
                    and _card_prefix_ok(n) and luhn_ok(n) and not overlaps(m.start(), m.end())):
                add("card", m.start(), m.end(), mask(n, 0, 4), True)

    for m in SVNR_RE.finditer(text):
        if svnr_ok(m.group(1)) and not overlaps(m.start(), m.end()):
            add("svnr", m.start(1), m.end(1), mask(m.group(1), 2, 1), True)

    for m in STEUER_RE.finditer(text):
        d = _digits(m.group(1))
        if overlaps(m.start(), m.end()) or not steuer_id_ok(d):
            continue
        strong = _near(text, m.start(), m.end(), CTX_TAX, 80, 10)
        add("tax_id" if strong else "id_number", m.start(1), m.end(1), mask(d, 2, 1), strong)

    for m in KVNR_RE.finditer(text):
        if kvnr_ok(m.group(1)) and _near(text, m.start(), m.end(), CTX_KV, 80, 10):
            add("kvnr", m.start(1), m.end(1), mask(m.group(1), 1, 1), True)

    for m in SSN_RE.finditer(text):
        if overlaps(m.start(), m.end()):
            continue
        strong = _near(text, m.start(), m.end(), CTX_SSN, 60, 10)
        add("ssn" if strong else "id_number", m.start(), m.end(), mask(m.group(0), 0, 4), strong)

    for m in PAN_RE.finditer(text):
        strong = _near(text, m.start(), m.end(), CTX_PAN, 60, 10)
        add("pan" if strong else "id_number", m.start(), m.end(), mask(m.group(0), 2, 1), strong)

    for m in AADHAAR_RE.finditer(text):
        d = _digits(m.group(1))
        if overlaps(m.start(), m.end()) or not verhoeff_ok(d):
            continue
        strong = _near(text, m.start(), m.end(), CTX_AADHAAR, 60, 10)
        add("aadhaar" if strong else "id_number", m.start(1), m.end(1), mask(d, 0, 4), strong)

    for m in ID_DOC_RE.finditer(text):
        val = m.group(2)
        if any(c.isdigit() for c in val) and not overlaps(m.start(2), m.end(2)):
            add("id_doc", m.start(2), m.end(2), mask(val, 1, 1), True)
    for m in MRZ_RE.finditer(text):
        if m.group(0).count("<") >= 5 and sum(c.isdigit() for c in m.group(0)) >= 6:
            add("id_doc", m.start(), m.end(), mask(m.group(0), 2, 0), True)

    for s, e, ymd in find_dates(text):
        if _near(text, s, e, CTX_DOB, 50, 0) and not overlaps(s, e):
            add("dob", s, e, ymd[6:8] + ".••.••••", True)

    if ocr:
        m = ID_DOC_WORDS.search(text)
        if m:
            add("id_doc", m.start(), m.end(), "image of " + m.group(0), True)
    if source == "prompt":
        for m in PASTED_IMAGE_RE.finditer(text):
            add("pasted_image", m.start(), m.end(), m.group(0), True, redact=False)

    # soft --------------------------------------------------------------
    for m in EMAIL_RE.finditer(text):
        addr = m.group(0)
        if EMAIL_IGNORE.search(addr):
            continue
        dom = addr.rsplit("@", 1)[1].lower()
        add("email_private" if dom in PRIVATE_DOMAINS else "email",
            m.start(), m.end(), mask_email(addr), False)

    phone_spans = []
    for rx in (PHONE_INTL, PHONE_CTX):
        for m in rx.finditer(text):
            g = 1 if rx is PHONE_CTX else 0
            s, e = m.start(g), m.end(g)
            n = _digits(m.group(g))
            raw_ph = m.group(g)
            if rx is PHONE_INTL and raw_ph.startswith("00") and (
                    "." in raw_ph or not re.search(r"[\s/()-]", raw_ph)):
                continue
            if 8 <= len(n) <= 15 and not overlaps(s, e) and not any(
                    s < pe and ps < e for ps, pe in phone_spans):
                phone_spans.append((s, e))
                add("phone", s, e, mask(m.group(g), 3, 2), False)

    for rx in (STREET_DE, STREET_DE2, STREET_EN, STREET_IN):
        for m in rx.finditer(text):
            add("address", m.start(), m.end(), mask_words(m.group(0)), False)
    for m in POSTCODE_CITY.finditer(text):
        word = m.group(0).split()[-1].split("-")[0]
        if word not in NOT_CITY and not overlaps(m.start(), m.end()):
            add("postcode_city", m.start(), m.end(), mask(m.group(0), 1, 0), False)
    for m in PERSON_RE.finditer(text):
        add("person", m.start(), m.end(), mask_words(m.group(0)), False)
    for m in BIC_RE.finditer(text):
        if _near(text, m.start(), m.end(), CTX_BIC, 30, 5):
            add("bic", m.start(), m.end(), mask(m.group(0), 4, 0), False)
    for rx, kind in ((HEALTH_RE, "health"), (FINANCE_RE, "finance"),
                     (PERSONAL_DOC_RE, "personal_doc")):
        for m in rx.finditer(text):
            add(kind, m.start(), m.end(), m.group(0), False, redact=False)

    # about-me (hashed, user's own values) ------------------------------
    if about_me is not None:
        for s, e, label in about_me.match(text, find_dates, EMAIL_RE):
            add("about_me", s, e, label, True)

    found.sort(key=lambda f: f.start)
    return found


def features(findings: list[Finding]) -> dict[str, int]:
    """Count soft findings per kind (the ML model's input)."""
    x = {k: 0 for k in SOFT_KINDS}
    for f in findings:
        if f.kind in x:
            x[f.kind] += 1
    return x


def redact(text: str, findings: list[Finding]) -> str:
    """Replace redactable spans with placeholders like [IBAN_1]."""
    spans = sorted((f for f in findings if f.redact), key=lambda f: (f.start, -(f.end - f.start)))
    out, pos, counter, seen = [], 0, {}, {}
    for f in spans:
        if f.start < pos:
            continue
        value = text[f.start:f.end]
        key = (f.kind, value)
        if key not in seen:
            counter[f.kind] = counter.get(f.kind, 0) + 1
            seen[key] = "[%s_%d]" % (f.kind.upper(), counter[f.kind])
        out.append(text[pos:f.start])
        out.append(seen[key])
        pos = f.end
    out.append(text[pos:])
    return "".join(out)
