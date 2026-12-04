#!/bin/bash
# LEAP-RAG for macOS: double-click this file in Finder (first time: right-click > Open).
cd "$(dirname "$0")"
if command -v python3 >/dev/null 2>&1; then
    python3 start.py "$@"
else
    echo "Python 3 is not installed. Install Python 3.12 from https://www.python.org/downloads/"
fi
read -r -p "Press Enter to close this window" _
