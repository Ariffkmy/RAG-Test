#!/usr/bin/env bash
# One-time setup for macOS / Linux.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
[ -f .env ] || cp .env.example .env
if command -v ollama >/dev/null; then
  ollama pull "${MXRAG_LLM_MODEL:-llama3.1:8b}"
  ollama pull "${MXRAG_EMBED_MODEL:-nomic-embed-text}"
else
  echo "Ollama not found – install it from https://ollama.com/download and re-run this script."
fi
echo "Done. Put your docs in ./knowledge, then: source .venv/bin/activate && python -m mxrag ingest && streamlit run app.py"
