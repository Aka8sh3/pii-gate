#!/bin/sh
# Runs the pii-gate hook with whatever Python 3 this machine has.
# If no Python is found the hook fails closed (exit 2 blocks the prompt/tool).
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 2   # python -m finds the piigate package from here
export PYTHONIOENCODING=utf-8
if command -v py >/dev/null 2>&1; then
  exec py -3 -X utf8 -m piigate hook "$1"
fi
for c in python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c "import sys; sys.exit(sys.version_info < (3, 8))" >/dev/null 2>&1; then
    exec "$c" -X utf8 -m piigate hook "$1"
  fi
done
echo "pii-gate: no Python 3 found, so the privacy check cannot run. Install Python 3 or disable the pii-gate plugin." >&2
exit 2
