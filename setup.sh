#!/usr/bin/env bash
# One-shot setup for Ubuntu 24.04, CPU only.
#
#   chmod +x setup.sh
#   ./setup.sh
#
# Then, in every new terminal:  source venv/bin/activate

set -e

echo "=== 1. system packages ==="
# apt update exits non-zero if ANY configured repo fails - including unrelated
# third-party ones (jenkins, docker, ppas) with expired keys. That must not
# abort this script, so failure here is tolerated and reported.
if ! sudo apt update; then
    echo
    echo "  NOTE: 'apt update' reported errors above."
    echo "  If they mention a third-party repo (jenkins, docker, a PPA), that is"
    echo "  unrelated to this project and safe to ignore - continuing."
    echo
fi
sudo apt install -y python3-venv python3-pip ffmpeg

echo
echo "=== 2. virtual environment ==="
if [ ! -d venv ]; then
    python3 -m venv venv
    echo "created venv/"
else
    echo "venv/ already exists, reusing it"
fi

echo
echo "=== 3. PyTorch, CPU build ==="
echo "using the CPU index so pip does not pull ~3GB of unusable CUDA packages"
./venv/bin/pip install --upgrade pip
./venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu

echo
echo "=== 4. everything else ==="
./venv/bin/pip install -r requirements.txt

echo
echo "=== 5. api key ==="
if [ ! -f .env ]; then
    cp .env.example .env
    echo "created .env - now open it and paste your Groq key"
    echo "  free key, no card: https://console.groq.com"
else
    echo ".env already exists, leaving it alone"
fi

echo
echo "=== check ==="
./venv/bin/python -c "import torch, faiss, sentence_transformers, faster_whisper; \
print('torch     ', torch.__version__); \
print('cuda avail', torch.cuda.is_available(), '(False is correct on CPU)'); \
print('faiss     ', faiss.__version__); \
print('all imports OK')"
ffmpeg -version | head -1
echo "cores available: $(nproc)"

echo
echo "=== tests (offline, about 10 seconds) ==="
./venv/bin/python -m pytest -q || echo "  some tests failed - see docs/TESTING.md"

echo
echo "checking real models and your LLM (downloads ~220MB on first run):"
echo "  ./venv/bin/python verify_setup.py"
echo
echo "done. next:"
echo "  source venv/bin/activate"
echo "  python3 ingest.py --url \"https://www.youtube.com/watch?v=...\" --name os_lec08"
echo "  streamlit run app.py"
