#!/usr/bin/env python3
"""
Stage 4 - ask a question from the terminal

Thin wrapper. The real work lives in:
    pipeline.py    retrieval -> evidence selection -> context -> answer
    retrieval.py   dense + BM25 + RRF + reranking
    leap_path.py   LEAP-RAG evidence path
    llm.py         OpenAI-compatible / Groq / Ollama, answer length, output language

Usage:
  python3 stage4_ask.py --index index_slide                       # LEAP-RAG (default)
  python3 stage4_ask.py --index index_slide --method hybrid       # top-k baseline
  python3 stage4_ask.py --index index_slide --method dense        # conventional RAG
  python3 stage4_ask.py --index index_slide --q "what is a deadlock?" --show-chunks
  python3 stage4_ask.py --index index_slide --lecture os_lec01 --json
  python3 stage4_ask.py --index index_slide --study --q "what is 2NF?"     # study mode
  python3 stage4_ask.py --index index_slide_multi --language Telugu
  python3 stage4_ask.py --index index_slide --mode bm25 --rerank   # legacy ablation flags
"""

import argparse
import json
import logging
import sys

import config
import llm
import pipeline
from retrieval import Retriever


def show(resp, show_chunks):
    md = resp["metadata"]
    if show_chunks:
        print(f"\n--- evidence ({md['method_label']}, rerank "
              f"{'on' if md['rerank_applied'] else 'off'}) ---")
        for e in resp["evidence"]:
            sc = e["scores"].get("rerank_score", e["scores"].get("relevance",
                                 e["scores"].get("rrf_score", e["scores"].get("dense_score", 0))))
            slide = f"slide {e['slide_id']}" if e["slide_id"] is not None else "no slide"
            print(f"[{e['n']}] {e['time_label']}  {slide}  {e['role']:12s} {sc:+.3f}")
            for r in e["reasons"]:
                print(f"      - {r}")
            print(f"    {e['text'][:150]}...")
        if md.get("rerank_error"):
            print(f"  (reranker unavailable: {md['rerank_error']})")
        if resp.get("evidence_path") and resp["evidence_path"]["rejected"]:
            for r in resp["evidence_path"]["rejected"]:
                print(f"  rejected {r['chunk_id']}: {r['reason']}")

    if resp["status"] != "retrieval_only":
        print("\n--- answer ---")
    if resp["status"] == "error":
        print(resp["explanation"])
        return
    if resp["answer"]:
        print(resp["answer"])
    if resp["explanation"]:
        print("\n" + resp["explanation"])

    if resp["evidence"]:
        print("\n--- sources ---")
        for e in resp["evidence"]:
            mark = "*" if e["cited"] else " "
            where = e["video_url"] or f"{e['video_id']} @ {pipeline.fmt_time(e['start'])}"
            print(f"{mark}[{e['n']}] {pipeline.fmt_time(e['start'])}  {where}")
        if md.get("invalid_citations"):
            print(f"  WARNING: answer cited non-existent excerpts {md['invalid_citations']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="index_slide")
    ap.add_argument("--q", default=None, help="ask one question and exit")
    ap.add_argument("--method", choices=list(pipeline.METHODS), default=None,
                    help="leap (default), hybrid top-k, or dense top-k")
    ap.add_argument("--k", type=int, default=config.TOP_K)
    ap.add_argument("--candidates", type=int, default=config.CANDIDATES)
    ap.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default=None,
                    help="legacy: top-k with this retriever (implies --method hybrid)")
    ap.add_argument("--rerank", action="store_true", help="legacy: rerank with --mode")
    ap.add_argument("--no-rerank", action="store_true",
                    help="skip the cross-encoder (e.g. model not downloaded)")
    ap.add_argument("--lecture", action="append", default=None,
                    help="restrict to a lecture id (repeatable)")
    ap.add_argument("--backend", choices=["openai", "groq", "ollama", "auto"],
                    default=config.LLM_BACKEND)
    ap.add_argument("--model", default=None)
    ap.add_argument("--detail", choices=list(llm.DETAIL_PROMPTS), default="normal")
    ap.add_argument("--language", choices=list(llm.LANGUAGES), default="English")
    ap.add_argument("--show-chunks", action="store_true",
                    help="print the evidence and why each piece was chosen")
    ap.add_argument("--retrieval-only", action="store_true", help="no LLM call")
    ap.add_argument("--json", action="store_true", help="print the full response as JSON")
    ap.add_argument("--study", action="store_true",
                    help="study mode: the lecturer's full explanation + learn first + comes next")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    method = args.method or ("hybrid" if args.mode else "leap")
    rerank = False if args.no_rerank else (args.rerank if args.mode else None)

    try:
        retr = Retriever(args.index, verbose=not args.json)
    except (FileNotFoundError, RuntimeError) as e:
        sys.exit(str(e))
    if args.lecture:
        unknown = set(args.lecture) - set(retr.video_ids)
        if unknown:
            sys.exit(f"unknown lecture(s) {sorted(unknown)}. available: {retr.video_ids}")

    def ask(q):
        if args.study:
            import study
            r = study.study(retr, q, video_ids=args.lecture, backend=args.backend,
                            model=args.model, rerank=not args.no_rerank,
                            generate=not args.retrieval_only)
            print(json.dumps(r, indent=2, ensure_ascii=False) if args.json else "", end="")
            if not args.json:
                study.print_study(r)
            return
        resp = pipeline.answer_question(
            retr, q, method=method, k=args.k, candidates=args.candidates,
            video_ids=args.lecture, backend=args.backend, model=args.model,
            detail=args.detail, language=args.language, mode=args.mode,
            rerank=rerank, generate=not args.retrieval_only)
        if args.json:
            print(json.dumps(resp, indent=2, ensure_ascii=False))
        else:
            show(resp, args.show_chunks or args.retrieval_only)

    if args.q:
        ask(args.q)
        return
    print(f"[{pipeline.METHODS[method]['label']}] ask a question, or blank line to quit\n")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        ask(q)
        print()


if __name__ == "__main__":
    main()
