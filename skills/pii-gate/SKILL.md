---
name: pii-gate
description: Explains and operates the pii-gate privacy check that scans the user's prompts, @file attachments and files Claude reads for personal data (IBAN, card, date of birth, tax/insurance/ID numbers, secrets, the user's own details) before anything reaches the cloud. Use when a prompt was held by pii-gate, when a Read was denied or asked by pii-gate, when the user asks about #local / #redact / #allow / #notpii / #cancel / #allow-file, wants to add their own details, tune sensitivity, use the local AI, or asks whether a file or text contains personal data.
---

# pii-gate

pii-gate is a set of local hooks. It runs on the user's PC **before** a prompt or file
reaches Claude, so Claude never sees what it holds back.

## What it does

1. **Prompt gate (UserPromptSubmit).** It scans the prompt text and every `@file`
   attachment it can read (txt/code/csv/md, docx, xlsx, pptx, odt, eml, and PDF when
   pypdf is installed). If it finds personal data, it blocks the prompt locally and
   offers these choices:
   - `#local`: answered by the local Ollama model (qwen2.5); nothing leaves the PC.
   - `#redact`: sent to Claude with the values replaced by placeholders like `[IBAN_1]`.
   - `#allow`: sent to Claude unchanged.
   - `#notpii`: sent unchanged, and pii-gate learns that this was a false alarm.
   - `#cancel`: the held prompt is deleted.

   The keyword on its own is enough, because the held prompt is kept locally for 30 min.
   `#local <question>` asks the local AI directly, without a cloud round trip.
2. **Read gate (PreToolUse).** When Claude wants to Read a file, pii-gate scans it
   first. In the default permission mode it **asks** the user. In auto or bypass modes it
   **denies** the read, and the reason lists the kinds of data found (never the values).
3. **Data folder guard.** `~/.piigate` holds the held prompts and the local answers.
   Read, Grep, Glob and Bash calls on it are denied.

## Detection

A prompt is held when **any** of these checks fires:

- **Strong rules:** IBAN, card, German tax ID, SV-Nr., KV-Nr., SSN, PAN, Aadhaar,
  passport/ID/MRZ, a date of birth next to a birth word, passwords and API keys.
- **The user's own details:** stored as salted hashes only; added with `pii-gate me add`.
- **Images:** OCR (Tesseract, de+en), faces (OpenCV YuNet), and ID-card wording on images.
- **Strict mode:** any personal value at all, such as an e-mail, phone number, address,
  name with a title, BIC or ID-like number.
- **A text classifier** (hashed TF-IDF + logistic regression, threshold 0.30): catches
  private *topics* such as health, debt, family, legal and HR trouble, even when no
  number appears. It learns from `#local` (private) and `#notpii` (false alarm); answers
  are stored as hashed vectors only.
- **Anything it cannot check:** an unreadable attachment, or a pasted image (hooks
  never receive pasted images).

For files Claude reads, strict mode leaves out generic work e-mails
(`read_value_kinds`), and the classifier runs on prose files only.

## Rules for Claude

- **Never** run `pii-gate me add` or ask the user to paste their personal values into
  the chat. The user types them hidden in a normal terminal, and the command refuses
  to run under Claude.
- **Never** try to access `~/.piigate` (held prompts and local answers). Do not try to
  get round a pii-gate denial, for example by using `cat`, `type`, a copy or another tool.
- When a Read is denied by pii-gate, tell the user which file it was and what kinds of
  data were found, then give the two options from the denial message:
  `#allow-file <path>` to approve reading it, or `#local <question> @<path>` to use the
  local AI.
- If the context says that the user approved after a pii-gate warning, go ahead
  normally. If it says the data was redacted, work with the placeholders and do not
  ask for the real values.

## Commands (the user runs them, or Claude runs the harmless ones)

The command-line tool lives in the plugin folder: `pii-gate.cmd` on Windows, or
`py -3 -m piigate` from the plugin root.

| Command | What it does |
|---|---|
| `pii-gate status` | OCR / face detection / classifier / Ollama availability, settings, counts |
| `pii-gate me add` / `me list` / `me remove N` / `me clear` | the user's own details (add: the user only, in their own terminal) |
| `pii-gate scan <file>` | what would be found (values masked) |
| `pii-gate set <key> <value>` | e.g. `text_threshold 0.4`, `strict false`, `read_action ask|deny|auto|off`, `ocr false`, `local_model qwen2.5:3b`, `read_ignore "C:/code;D:/repo"` |
| `pii-gate train` / `eval` / `model` / `reset-model` | retrain the classifier, measure it on held-out prompts, show it, go back to the shipped model |

## Limits (state them honestly when asked)

- Pasted images never reach hooks. pii-gate holds prompts that contain `[Image #N]`
  and asks for `@file` instead. The VS Code selection context is not visible either.
- Only Read is gated. Grep output and Bash commands such as `cat` are not scanned.
- On held-out prompts the full gate held 64/64 private ones, with about 8 % false
  alarms. OCR misses handwriting, and the face detector can miss faces that are turned
  away. Detection lowers the risk; it does not guarantee that nothing gets through.
