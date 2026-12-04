# Upgrading to the LEAP-RAG version

Back up first, then copy only code and docs (this cannot touch .env, venv/,
lectures/ or data/):

    unzip lecture-rag-leap.zip -d /tmp/new
    cd ~/path/to/lecture-rag
    cp /tmp/new/lecture-rag/*.py .
    cp /tmp/new/lecture-rag/*.md /tmp/new/lecture-rag/requirements.txt /tmp/new/lecture-rag/pytest.ini .
    cp /tmp/new/lecture-rag/.env.example /tmp/new/lecture-rag/setup.sh .
    cp -r /tmp/new/lecture-rag/docs /tmp/new/lecture-rag/tests /tmp/new/lecture-rag/fixtures .

Then:

    source venv/bin/activate
    pip install -r requirements.txt          # adds pytest, matplotlib
    python3 -m pytest                        # should all pass, offline
    rm -rf index_fixed index_slide __pycache__
    python3 stage3_index.py --chunking slide # rebuild; does NOT re-transcribe
    python3 stage3_index.py --chunking fixed

Rebuild is required: chunks now carry slide keys, and the old slide-aware
chunking dropped transcript text after the last detected slide.

Your existing .env keeps working (GROQ_API_KEY). New optional settings are
listed in .env.example.

---

# (Earlier) Upgrading an existing checkout


## Replace these files
    fetch_lecture.py      stage3_index.py      stage4_ask.py
    app.py                README.md            requirements.txt
    RUNNING_LOCALLY.md

## Add these (new)
    retrieval.py          llm.py               stage9_evaluate.py

## Unchanged - your copies are fine either way
    stage1_transcribe.py  stage2_slides.py     setup.sh
    .env.example          .gitignore

## NEVER overwrite
    .env                  your API key lives here
    venv/                 your installed packages
    lectures/             the videos you spent hours downloading
    data/                 transcripts and slides - expensive to regenerate

Easiest safe method: unzip elsewhere, then copy the code files in.

    unzip lecture-rag.zip -d /tmp/new
    cd ~/Pictures/MM/files/lecture-rag
    cp /tmp/new/lecture-rag/*.py .
    cp /tmp/new/lecture-rag/*.md .
    cp /tmp/new/lecture-rag/requirements.txt .

That copies only code and docs. It cannot touch .env, venv/, lectures/ or
data/, because none of those match those patterns.

## Then, in order

    source venv/bin/activate
    pip install rank-bm25 streamlit

Delete the old indexes - they MUST be rebuilt:

    rm -rf index_fixed index_slide __pycache__

Why: meta.json now stores the query/passage prefixes each embedding model
needs. An old index has no prefix recorded, so retrieval silently falls back
to an empty prefix and quality drops with no error message. Chunk text also
includes slide text from the lecture PDF (stage10_pdf.py) when available -
there is no OCR of video frames, despite the field being named `ocr_text`. Old indexes are stale in two ways at once.

Rebuild:

    python3 stage3_index.py --chunking fixed
    python3 stage3_index.py --chunking slide

Rebuilding is cheap - seconds to a minute. It does NOT re-transcribe.

## Optional cleanup

    rm -rf data/which_ai_wins          # the test video, if still around
    rm -f lectures/which_ai_wins*.mp4
    rm -f lectures/*_preview*s.mp4     # preview clips

## Check it worked

    python3 -c "import retrieval, llm; print('modules OK')"
    python3 stage4_ask.py --index index_slide --mode hybrid --q "what is a deadlock?"
    streamlit run app.py
