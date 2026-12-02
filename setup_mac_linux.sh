#!/bin/bash
# One-time setup on macOS / Linux, then start the app with:  source .venv/bin/activate && python app/server.py
cd "$(dirname "$0")"
python3 -m venv .venv && source .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt
echo "Setup finished. Start the app: source .venv/bin/activate && python app/server.py  ->  http://127.0.0.1:5000"
