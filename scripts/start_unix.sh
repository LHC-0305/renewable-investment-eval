#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"
if [ -x ".venv/bin/python" ]; then
    exec ".venv/bin/python" -m streamlit run app.py
else
    exec python3 -m streamlit run app.py
fi
