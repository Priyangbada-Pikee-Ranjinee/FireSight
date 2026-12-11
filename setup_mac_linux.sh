#!/bin/bash
# One-time setup on macOS / Linux, then start the app with:  .venv/bin/python app/server.py
# Needs Python 3.10, 3.11 or 3.12.
cd "$(dirname "$0")"
PY=""
for v in python3.12 python3.11 python3.10; do
  if command -v "$v" >/dev/null 2>&1; then PY="$v"; break; fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10-3.12 not found. Install Python 3.12 and run this script again."
  exit 1
fi
echo "Using: $PY"
rm -rf .venv
"$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
echo "Setup finished. Start the app: .venv/bin/python app/server.py  ->  http://127.0.0.1:5000"
