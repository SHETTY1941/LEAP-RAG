#!/bin/bash
# LEAP-RAG for Linux (and macOS terminals):  bash start.sh   or   ./start.sh
cd "$(dirname "$0")"
if ! command -v python3 >/dev/null 2>&1; then
    echo "Python 3 is not installed. Ubuntu/Debian: sudo apt install -y python3 python3-venv"
    exit 1
fi
if ! python3 -c "import venv, ensurepip" >/dev/null 2>&1; then
    echo "Python's venv module is missing. Ubuntu/Debian: sudo apt install -y python3-venv"
    exit 1
fi
exec python3 start.py "$@"
