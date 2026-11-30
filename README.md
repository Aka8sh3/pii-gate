# pii-gate

pii-gate is a local privacy gate for Claude Code. It works in the terminal and in the
VS Code extension. Before a prompt, its `@file` attachments (images included) or a file
Claude wants to read leaves your PC, pii-gate scans them for personal data. When it finds
some, it holds the prompt and asks what to do:

```
🔒 pii-gate held this prompt on your PC — nothing was sent.

Found:
  • Date of birth — 14.••.•••• — in prompt
  • IBAN (bank account) — DE44••••••••••••••4931 — in prompt
  • Face / photo of a person — 1 face(s) — in team_photo.jpg
  • Text classifier: 98% private — because of: “gehalt”, “schulden”

Type one of these (the keyword alone is enough; the prompt is kept locally for 30 min):
  #local   → answer with your local AI (qwen2.5:7b); nothing leaves the PC
  #redact  → send to Claude with personal values replaced by placeholders
  #allow   → send to Claude unchanged
  #cancel  → forget it
```

## How it decides

A prompt (or a file Claude reads) is held when **any** of these is true:

| # | Check | Examples |
|---|---|---|
| 1 | **Strong rules** (check digits / context) | IBAN (mod-97, real country + length), card (Luhn + grouping), Steuer-ID, SV-Nr., KV-Nr., SSN, PAN, Aadhaar (Verhoeff), passport / ID / MRZ, date of birth next to a birth word, passwords / API keys / private keys |
| 2 | **Your own details** (salted hashes only) | your name, street, IBAN, birthday, phone, e-mail |
| 3 | **Images** | a face in a photo (OpenCV YuNet CNN), ID-card wording in OCR text, anything above found by OCR |
| 4 | **Strict mode**: any personal value | e-mail, phone, street, postcode + city, a name with a title, BIC, ID-like number |
| 5 | **Text classifier** ≥ 0.30 | "I was diagnosed with…", "my wife doesn't know…", "Ich habe 9.000 € Schulden…" |
| 6 | **Unreadable attachment** or **pasted image** | pii-gate cannot check it, so it holds it |

### The text classifier

Hashed TF-IDF features (word unigrams + bigrams, character 4-grams for German compounds,
plus the detector findings as tokens) and **logistic regression**, trained with AdaGrad in
pure Python. It is trained on a synthetic, labelled DE+EN corpus (`piigate/corpus.py`,
~3,400 prompts) with hard negatives from engineering and medical-device work (code with
`dob`/`salary` fields, ventilator firmware, "what are flu symptoms?").

It is measured on hand-written prompts that were **never used for training**, with
detectors, strict mode and classifier all switched on:

| Set | Private prompts held | Harmless prompts held (false alarms) |
|---|---|---|
| Tuning set (used to find gaps in the corpus) | 44 / 44 | 4 / 45 |
| Fresh set (written after the corpus was final, measured once) | 20 / 20 | 1 / 20 |

It keeps learning from you: `#local` = "this was private" and `#notpii` = "false alarm".
Your answers are saved only as **hashed feature vectors** (not text), weighted ×5, and
the model is retrained in the background (a few seconds). Check it with `pii-gate eval`.

### Files Claude reads

The same checks run before every Read. Two differences keep coding sessions usable:
- Strict mode for reads covers private e-mails, phones, addresses, titled names and BIC
  (`read_value_kinds`), but not the generic work e-mails found in almost every repo.
- The classifier runs only on prose files (documents, PDFs, e-mails, text, images).

On 4,695 files from real code repos, about 2 % would trigger a prompt (gmail addresses,
phone numbers and test passwords in code).

In the default permission mode you get an **ask** dialog. In auto or bypass modes the read
is **denied**, and Claude tells you to type `#allow-file <path>` or to use `#local <question> @<path>`.

### Images

Image attachments (`@photo.jpg`), scanned PDF pages and pictures embedded in
Word / PowerPoint / Excel / e-mails are OCR'd with Tesseract (German + English, shipped in
`tessdata/`) and checked for faces with OpenCV's YuNet face detector (`models/`).

**Pasted images cannot be checked:** Claude Code gives hooks only the prompt text, never
the image. When the prompt shows `[Image #1]`, pii-gate holds it and asks you to attach the
image as `@path` instead (then it is scanned), or to paste it again behind `#allow`.

## Install

Straight from GitHub (you need read access to this repository):

```
claude plugin marketplace add Aka8sh3/pii-gate
claude plugin install pii-gate@pii-gate
```

Or from a local clone:

```
git clone https://github.com/Aka8sh3/pii-gate.git
claude plugin marketplace add <path-to>\pii-gate
claude plugin install pii-gate@pii-gate
```

Restart Claude Code or VS Code afterwards. You need Python 3.8 or newer (the `py`
launcher on Windows). The core uses only the standard library. Recommended extras:

| For | Install |
|---|---|
| PDFs | `py -3 -m pip install pypdf` (and `pymupdf` for rendering scanned pages) |
| Image OCR | Tesseract OCR (`winget install UB-Mannheim.TesseractOCR`) |
| Faces | `py -3 -m pip install opencv-python-headless pillow` |
| `#local` | Ollama with `qwen2.5:7b` (or 3b; `pii-gate set local_model qwen2.5:3b`) |

`pii-gate status` shows what is available. If OCR is missing, images count as unreadable,
so they are held.

## Add your own details (do this yourself, in a normal terminal)

```
<path-to>\pii-gate\pii-gate.cmd me add
```

(If you installed from GitHub, the plugin folder is under
`%USERPROFILE%\.claude\plugins\marketplaces\pii-gate`.)

You pick a kind (text / number / phone / date / email), give it a label, and type the
value hidden. Only a salted SHA-256 hash is stored in `%USERPROFILE%\.piigate\about_me.json`.
The command refuses to run under Claude.

## Other commands

```
pii-gate status            # OCR, faces, classifier, Ollama, settings, counts
pii-gate scan <file>       # what would be found (masked) and the decision
pii-gate set <key> <value> # strict, text_threshold, read_action, ocr, faces, local_model, read_ignore ...
pii-gate train             # retrain the classifier with your answers (also runs automatically)
pii-gate eval              # measure the active classifier on the held-out prompts
pii-gate model | reset-model
```

## Limits

- Pasted screenshots and the VS Code selection context never reach hooks. pii-gate holds
  prompts with `[Image #N]`; use `@file` for images that should be checked.
- Only Read is gated. Grep output and `cat` through Bash are not scanned.
- OCR does not read handwriting well, and faces turned away from the camera can be
  missed. The classifier was trained on synthetic prompts, so expect some false alarms;
  answer `#notpii` and it adapts.
- Detection lowers the risk; it does not guarantee that nothing gets through.

## Tests

```
py -3 -m unittest discover -s tests
```

The tests use synthetic data only, including a fake local Ollama server and a generated
image with an IBAN for the OCR test.

Third-party files (OCR language data, face model): see `LICENSES/THIRD_PARTY.md`.
