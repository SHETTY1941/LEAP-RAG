#!/usr/bin/env python3
"""
LEAP-RAG evidence path construction - the research contribution.

Conventional RAG passes the top-k chunks to the LLM, ordered by score. Those
chunks are chosen independently: three near-identical recaps can crowd out
the earlier segment that defined the concept, and the LLM receives the lecture
as jump cuts in score order.

LEAP-RAG instead selects a bounded, ordered SEQUENCE of segments:

    reranked candidates  ->  expand  ->  score  ->  greedy path selection  ->  order

1. EXPAND the pool beyond the candidate list with two kinds of structural
   evidence the independent retrievers cannot see:
     neighbours     the chunk before/after each top seed in lecture order
     prerequisites  the chunk where a term the top seed relies on is FIRST
                    introduced (earlier in the same lecture). This ordering
                    signal follows Pan et al., "Prerequisite Relation Learning
                    for Concepts in MOOCs", ACL 2017 - cite it.

2. SCORE every pool item for relevance r_i in [0,1]:
     raw_i = cross-encoder logit (if reranking ran) else dense cosine
     r_i   = min-max normalise raw_i over the pool

3. SELECT greedily. Given already-selected set S, each remaining candidate i
   gets the marginal score

     g(i|S) = w_rel*r_i + w_con*C(i,S) + w_tmp*T(i,S) - w_red*R(i,S)

     C(i,S) conceptual link to the path = max_j c(i,j), where
            c(i,j) = max( min(1, J(i,j)/J_ref),          shared salient terms
                          1.0 if prerequisite link,      one introduces a term the other uses
                          0.8 if example link )          an example sharing a salient term
     T(i,S) temporal continuity = max_j exp(-gap(i,j)/tau), same lecture only
     R(i,S) redundancy = max(0, (maxcos(i,S) - soft) / (1 - soft))
            and i is REJECTED outright if maxcos >= hard or it overlaps a
            selected chunk's time span by >= 50%.

   Admission rule (so temporal/conceptual bonuses cannot drag in irrelevant
   material): r_i >= min_relevance, OR r_i >= min_support_relevance AND i has
   a prerequisite/example link to the path. Selection stops at max_segments,
   when the word budget is full, or when the best g falls below min_gain.

   Why a soft redundancy threshold: conceptually related chunks are, by
   definition, somewhat similar. Penalising all similarity would cancel the
   conceptual-link bonus. Only near-paraphrases are penalised.

4. ORDER the selection as the lecture taught it: grouped by lecture (lectures
   ordered by their best relevance), chronological within a lecture.

Every weight is a configurable heuristic (config.LeapConfig). None of them is
scientifically validated; tune on held-out annotated questions.

Each selected step records its role (core / prerequisite / example /
continuation / supporting) and human-readable reasons, so the path is
explainable in the UI and in the viva.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from config import LeapConfig
from retrieval import tokenize

# ---------------------------------------------------------------- vocabulary

STOPWORDS = set("""
a about above across after afterwards again against all almost alone along already
also although always am among amongst an and another any anyhow anyone anything
anyway anywhere are around as at back be became because become becomes been before
beforehand behind being below beside besides between beyond both but by can cannot
could did do does doing done down due during each eg either else elsewhere enough
etc even ever every everyone everything everywhere except few for former formerly
from further get gets getting give given go goes going gonna got had has have having
he hence her here hereby herein hers herself him himself his how however i ie if in
indeed into is it its itself just keep keeps kept last latter least less let lets
like made make makes many may me meanwhile might more moreover most mostly much must
my myself namely neither never nevertheless next no nobody none noone nor not nothing
now nowhere of off often on once one only onto or other others otherwise our ours
ourselves out over own per perhaps please put rather re really right same say says
said see seem seemed seems several she should since so some somehow someone something
sometime sometimes somewhere still such take taken than that the their theirs them
themselves then thence there thereafter thereby therefore therein these they thing
things this those though through throughout thus to together too toward towards
under until up upon us use used uses using very via want wants was way we well were
what whatever when whence whenever where whereas whether which while who whoever
whole whom whose why will with within without would yes yet you your yours yourself
yourselves okay ok basically actually know look looking tell told mean means meaning
kind sort lot lots today first second third fourth time times new old good bad big
small sure again repeat simply clear clearly attention class lecture slide exam
remember note notice student students everyone welcome thank thanks ready move moving non
define defined defines summarise summarize summarised discuss discussed learn learned
learnt study studied consider considered call called given shown show showing
come comes came talk talking going let's we'll i'll we're you're it's that's there's
""".split())

EXAMPLE_CUES = re.compile(
    r"\b(for example|for instance|e\.g\.|example|let us take|let's take|"
    r"consider|suppose|imagine|illustrat\w*|say we have)\b", re.I)
DEFINITION_CUES = re.compile(
    r"\b(is defined as|defined as|definition|we call|is called|is known as|"
    r"refers to|what is|introduc\w*|stands for|the idea of|which means|means that)\b"
    r"|\b(?:a|an)\s+[\w'-]+(?:\s+[\w'-]+)?\s+is\s+(?:a|an|any\w*|the|when|where)\b",
    re.I)


def _singular(w: str) -> str:
    if len(w) <= 4:
        return w
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith("sses") or w.endswith("ches") or w.endswith("shes") or w.endswith("xes"):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and not w.endswith("us") and not w.endswith("is"):
        return w[:-1]
    return w


def concept_terms(text: str) -> set[str]:
    """
    Content words (singularised, stopwords removed) plus two-word terms such
    as 'mutual exclusion', 'circular wait', 'hold wait' (from "hold and wait").

    Two-word terms are formed only inside one sentence, from content words at
    most one stopword apart - otherwise junk pairs appear across sentence
    boundaries ("...banker's algorithm. Next class we will study...").
    A cheap, transparent stand-in for concept extraction.
    """
    terms = set()
    for sentence in re.split(r"(?<=[.!?\u0964])\s+", text or ""):
        toks = [_singular(t) for t in tokenize(sentence)]
        prev, gap = None, 0
        for t in toks:
            is_content = len(t) >= 3 and t not in STOPWORDS and not t.isdigit()
            if not is_content:
                gap += 1
                continue
            terms.add(t)
            if prev is not None and gap <= 1:
                terms.add(f"{prev} {t}")
            prev, gap = t, 0
    return terms


_DEF_SPLIT = re.compile(r"\s(?:is|are)\s+(?:defined as|called|known as|an?|any\w*|the|when|where)\s"
                        r"|\s(?:refers? to|means|stands for)\s", re.I)


def defined_terms(text: str) -> set[str]:
    """
    Terms a segment DEFINES: the subject of a definition sentence such as
    "A resource is anything...", "A deadlock is a situation...",
    "TLB refers to...". Only short subjects (at most five words) count.
    """
    out = set()
    for sentence in re.split(r"(?<=[.!?\u0964])\s+", text or ""):
        m = _DEF_SPLIT.search(sentence)
        if m:
            subject = sentence[:m.start()]
            # a definition's subject is a short noun phrase: no clause, no verb
            # ("Some resources are non-sharable, which means ..." is not one)
            if ("," in subject or re.search(r"\b(is|are|was|were|which|that)\b", subject, re.I)
                    or not 0 < len(subject.split()) <= 5):
                continue
            out |= concept_terms(subject)
    return out


def chunk_role(text: str) -> str:
    if EXAMPLE_CUES.search(text):
        return "example"
    if DEFINITION_CUES.search(text):
        return "definition"
    return "explanation"


# ---------------------------------------------------------------- lecture index

@dataclass
class LectureConcepts:
    """Per-lecture term statistics: which chunk first introduces each term."""
    terms: dict            # chunk idx -> set of salient terms
    first_seen: dict       # term -> chunk idx where it first occurs
    position: dict         # chunk idx -> position in lecture order


def lecture_concepts(chunks, order, max_df: float) -> LectureConcepts:
    all_terms = {i: concept_terms(chunks[i]["text"] + " " + (chunks[i].get("ocr_text") or ""))
                 for i in order}
    df = {}
    for ts in all_terms.values():
        for t in ts:
            df[t] = df.get(t, 0) + 1
    n = len(order)
    # tiny lectures: every term is "common", so do not filter at all
    limit = max_df * n if n >= 4 else n
    salient = {t for t, c in df.items() if c <= limit}
    terms = {i: ts & salient for i, ts in all_terms.items()}
    first_seen = {}
    for i in order:                                  # order is chronological
        for t in terms[i]:
            first_seen.setdefault(t, i)
    return LectureConcepts(terms, first_seen, {i: p for p, i in enumerate(order)})


# ---------------------------------------------------------------- results

@dataclass
class PathStep:
    chunk: dict
    role: str
    origin: str                 # retrieved | neighbour | prerequisite
    relevance: float            # normalised r_i
    raw_relevance: float
    marginal_score: float       # g(i|S) when it was picked
    components: dict            # the four terms of g
    pick_order: int             # 1 = anchor
    links: list = field(default_factory=list)   # (type, other_idx, detail)
    reasons: list = field(default_factory=list)

    def as_dict(self):
        return {"chunk_id": self.chunk["chunk_id"], "role": self.role,
                "origin": self.origin, "relevance": round(self.relevance, 4),
                "raw_relevance": round(self.raw_relevance, 4),
                "marginal_score": round(self.marginal_score, 4),
                "components": {k: round(v, 4) for k, v in self.components.items()},
                "pick_order": self.pick_order, "reasons": self.reasons}


@dataclass
class EvidencePath:
    steps: list                 # PathStep, final (lecture) order
    rejected: list              # {"chunk_id", "reason"}
    edges: list                 # concept graph edges among selected steps
    stats: dict
    config: dict
    relevance_source: str

    @property
    def chunks(self):
        return [s.chunk for s in self.steps]

    def as_dict(self):
        return {"steps": [s.as_dict() for s in self.steps], "rejected": self.rejected,
                "edges": self.edges, "stats": self.stats, "config": self.config,
                "relevance_source": self.relevance_source}


# ---------------------------------------------------------------- helpers

def _minmax(values):
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return [1.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


_SENT = re.compile(r"(?<=[.!?\u0964])\s+")


def _sentences(text):
    return [set(tokenize(s)) for s in _SENT.split(text) if len(tokenize(s)) >= 4]


def sentence_coverage(chunk_text, selected_texts, threshold=0.6):
    """
    Fraction of this chunk's words that sit in sentences which near-duplicate
    (token Jaccard >= threshold) a sentence of an already-selected chunk.
    Catches recaps that whole-chunk embeddings dilute with other content.
    """
    mine = _sentences(chunk_text)
    if not mine:
        return 0.0
    theirs = [s for t in selected_texts for s in _sentences(t)]
    covered = total = 0
    for s in mine:
        total += len(s)
        if any(len(s & o) / len(s | o) >= threshold for o in theirs if s | o):
            covered += len(s)
    return covered / total if total else 0.0


def _overlap_ratio(a, b):
    if a["video_id"] != b["video_id"]:
        return 0.0
    inter = min(a["end"], b["end"]) - max(a["start"], b["start"])
    shorter = min(a["end"] - a["start"], b["end"] - b["start"])
    return inter / shorter if shorter > 0 and inter > 0 else 0.0


def _gap(a, b):
    if a["video_id"] != b["video_id"]:
        return math.inf
    return max(0.0, max(a["start"], b["start"]) - min(a["end"], b["end"]))


def _words(c):
    return len(c["text"].split())


# ---------------------------------------------------------------- main entry

def build_evidence_path(query, candidates, retriever, cfg: LeapConfig | None = None,
                        word_budget: int | None = None, rerank_fn=None,
                        concept_jaccard_ref: float = 0.2) -> EvidencePath:
    """
    query       the student's question
    candidates  reranked candidate hits from Retriever.retrieve()
    retriever   gives access to all chunks, chunk vectors and lecture order
    rerank_fn   optional callable(query, [chunk]) -> [logit]; used to score
                expansion chunks on the same scale as the candidates. If the
                candidates were reranked and this is missing or fails, the
                whole pool falls back to dense cosine relevance.
    """
    cfg = cfg or LeapConfig()
    if not candidates:
        return EvidencePath([], [], [], {"pool": 0}, cfg.as_dict(), "none")

    chunks = retriever.chunks
    pool = {}                                   # idx -> origin
    for h in candidates:
        pool.setdefault(h["_idx"], "retrieved")

    videos = {chunks[i]["video_id"] for i in pool}
    lect = {v: lecture_concepts(chunks, retriever.video_order[v], cfg.max_term_df)
            for v in videos}
    query_terms = concept_terms(query)

    # ---- 1. expansion
    seeds = [h["_idx"] for h in candidates[:cfg.expand_seeds]]
    n_neigh = n_prereq = 0
    for s in seeds:
        v, p = retriever.position[s]
        order = retriever.video_order[v]
        for q in (p - 1, p + 1):
            if 0 <= q < len(order) and order[q] not in pool:
                pool[order[q]] = "neighbour"
                n_neigh += 1

    anchor_seed = seeds[0]
    lc = lect[chunks[anchor_seed]["video_id"]]
    seed_terms = lc.terms.get(anchor_seed, set())
    prereq_terms = sorted(
        (t for t in seed_terms
         if lc.first_seen.get(t) is not None
         and lc.position[lc.first_seen[t]] < lc.position[anchor_seed]
         and (t in query_terms or chunk_role(chunks[lc.first_seen[t]]["text"]) == "definition")),
        key=lambda t: (t not in query_terms, lc.position[lc.first_seen[t]]))
    for t in prereq_terms:
        if n_prereq >= cfg.max_prerequisites:
            break
        j = lc.first_seen[t]
        if j not in pool:
            pool[j] = "prerequisite"
            n_prereq += 1

    idxs = list(pool)

    # ---- 2. relevance
    by_idx = {h["_idx"]: h for h in candidates}
    reranked = all("rerank_score" in h for h in candidates)
    raw, source = None, None
    if reranked:
        missing = [i for i in idxs if i not in by_idx]
        extra = {}
        if missing and rerank_fn is not None:
            try:
                extra = dict(zip(missing, rerank_fn(query, [chunks[i] for i in missing])))
            except Exception:
                extra = None
        if not missing or extra:
            raw = [by_idx[i]["rerank_score"] if i in by_idx else extra[i] for i in idxs]
            source = "cross-encoder"
    if raw is None and retriever.vectors is not None:
        qv = retriever.query_vector(query)[0]
        raw = [float(retriever.vectors[i] @ qv) for i in idxs]
        source = "dense-cosine"
    if raw is None:                                # no vectors: rank-based
        n = len(candidates)
        rank = {h["_idx"]: r for r, h in enumerate(candidates)}
        raw = [(n - rank[i]) / n if i in rank else 0.0 for i in idxs]
        source = "candidate-rank"
    # Normalise to [0,1]. Min-max over the pool is used when the pool is large
    # enough to contain weak candidates. With a tiny pool (e.g. a lecture
    # filter leaves 2 chunks) min-max would force the 2nd-best to 0, so the
    # floor comes from a reference instead: the query's median cosine over the
    # whole index (dense), or a fixed logit span below the best (cross-encoder).
    if len(idxs) >= cfg.small_pool:
        rel_values = _minmax(raw)
    else:
        top = max(raw)
        if source == "dense-cosine":
            qv = retriever.query_vector(query)[0]
            floor = float(np.median(retriever.vectors @ qv))
        elif source == "cross-encoder":
            floor = top - cfg.ce_logit_span
        else:
            floor = min(raw)
        if floor >= top:                 # best candidate is below the reference
            floor = min(raw)
        rel_values = ([1.0] * len(raw) if top - floor < 1e-9 else
                      [min(1.0, max(0.0, (v - floor) / (top - floor))) for v in raw])
    rel = dict(zip(idxs, rel_values))
    raw_rel = dict(zip(idxs, raw))

    # ---- 3. pairwise relations
    def cos(i, j):
        if retriever.vectors is None:
            return 0.0
        return float(retriever.vectors[i] @ retriever.vectors[j])

    def terms_of(i):
        return lect[chunks[i]["video_id"]].terms.get(i, set())

    def link(i, j):
        """c(i,j) and an explanation of the strongest link type."""
        if chunks[i]["video_id"] != chunks[j]["video_id"]:
            ti, tj = terms_of(i), terms_of(j)
            shared = ti & tj
            jac = len(shared) / len(ti | tj) if ti | tj else 0.0
            return min(1.0, jac / concept_jaccard_ref), ("shared", sorted(shared)[:4])
        L = lect[chunks[i]["video_id"]]
        ti, tj = terms_of(i), terms_of(j)
        shared = ti & tj
        best = (0.0, None)
        if ti | tj:
            jac = len(shared) / len(ti | tj)
            best = (min(1.0, jac / concept_jaccard_ref), ("shared", sorted(shared)[:4]))
        # prerequisite: the earlier one first introduces a term the later uses.
        # Graded so incidental words cannot make a strong link. Per term:
        # 1.0 if the question uses it, 0.5 for a multi-word term, 0.25 for a
        # single word; x0.6 unless the earlier chunk reads as a definition.
        # strength = min(1, strongest term + 0.1 per additional term)
        early, late = (i, j) if L.position[i] < L.position[j] else (j, i)
        intro = [t for t in terms_of(late) if L.first_seen.get(t) == early]
        if intro:
            defines = chunk_role(chunks[early]["text"]) == "definition"
            weight = lambda t: ((1.0 if t in query_terms else (0.5 if " " in t else 0.25))
                                * (1.0 if defines else 0.6))
            strength = min(1.0, max(weight(t) for t in intro) + 0.1 * (len(intro) - 1))
            if strength > best[0]:
                top = sorted(intro, key=lambda t: (-weight(t), t))[:3]
                best = (strength, ("prerequisite", early, top))
        if shared and 0.8 > best[0] and (chunk_role(chunks[i]["text"]) == "example"
                                         or chunk_role(chunks[j]["text"]) == "example"):
            best = (0.8, ("example", sorted(shared)[:3]))
        return best

    # ---- 4. greedy selection
    selected, rejected, rejected_ids = [], [], set()
    words_used = 0
    budget = word_budget if word_budget else math.inf
    n_inadmissible = 0
    picks = []

    while len(selected) < cfg.max_segments:
        best = None
        for i in idxs:
            if i in selected or i in rejected_ids:
                continue
            c_i = chunks[i]
            if selected:
                maxcos = max(cos(i, j) for j in selected)
                dup_time = max(_overlap_ratio(c_i, chunks[j]) for j in selected)
                cover = sentence_coverage(c_i["text"], [chunks[j]["text"] for j in selected])
                if maxcos >= cfg.redundancy_hard or dup_time >= 0.5 or cover >= 0.8:
                    other = max(selected, key=lambda j: cos(i, j))
                    if maxcos >= cfg.redundancy_hard:
                        reason = (f"near-duplicate of {chunks[other]['chunk_id']} "
                                  f"(cosine {maxcos:.2f})")
                    elif cover >= 0.8:
                        reason = f"{cover:.0%} of its sentences repeat selected segments"
                    else:
                        reason = "overlaps a selected segment's time span"
                    rejected.append({"chunk_id": c_i["chunk_id"], "reason": reason})
                    rejected_ids.add(i)
                    continue
                if words_used + _words(c_i) > budget:
                    continue
                links = [(link(i, j), j) for j in selected]
                (conn, conn_info), conn_j = max(links, key=lambda x: x[0][0])
                gaps = [_gap(c_i, chunks[j]) for j in selected]
                temp = max(math.exp(-g / cfg.temporal_tau) if g != math.inf else 0.0
                           for g in gaps)
                red = max(cover,
                          max(0.0, (maxcos - cfg.redundancy_soft) / (1 - cfg.redundancy_soft)))
                near_j = min(selected, key=lambda j: _gap(c_i, chunks[j]))
            else:
                conn, conn_info, conn_j, temp, red, near_j = 0.0, None, None, 0.0, 0.0, None

            # a structural link only vouches for a candidate if it points at a
            # step that is itself strongly relevant - stops chains of weak links
            structural = (conn_info is not None
                          and conn_info[0] in ("prerequisite", "example")
                          and rel[conn_j] >= cfg.min_relevance)
            if not (rel[i] >= cfg.min_relevance
                    or (structural and rel[i] >= cfg.min_support_relevance)):
                continue
            g = (cfg.w_relevance * rel[i] + cfg.w_concept * conn
                 + cfg.w_temporal * temp - cfg.w_redundancy * red)
            if best is None or g > best[0] or (g == best[0] and rel[i] > rel[best[1]]):
                best = (g, i, {"relevance": rel[i], "concept": conn,
                               "temporal": temp, "redundancy": red}, conn_info, conn_j, near_j)

        if best is None:
            break
        g, i, comp, conn_info, conn_j, near_j = best
        if selected and g < cfg.min_gain:
            break
        selected.append(i)
        words_used += _words(chunks[i])
        picks.append((i, g, comp, conn_info, conn_j, near_j))

    # ---- 4b. question coverage: every concept the question names should be covered by a
    # step. Multi-part questions ("how do X and Y relate") need evidence for each part;
    # relevance-led selection can cover the main part and miss the other. Only terms that
    # are meaningful in this lecture count, and the usual limits still apply.
    if getattr(cfg, "cover_question", False) and selected:
        lecture_terms = set()
        for i in idxs:
            lecture_terms |= terms_of(i)
        def uncovered():
            have = set()
            for j in selected:
                have |= terms_of(j)
            return {t for t in query_terms if t in lecture_terms and t not in have}
        missing = uncovered()
        while missing and len(selected) < cfg.max_segments:
            best = None
            for i in idxs:
                if i in selected or i in rejected_ids or rel[i] < cfg.min_support_relevance:
                    continue
                gain = terms_of(i) & missing
                if not gain or words_used + _words(chunks[i]) > budget:
                    continue
                c_i = chunks[i]
                maxcos = max(cos(i, j) for j in selected)
                if (maxcos >= cfg.redundancy_hard
                        or max(_overlap_ratio(c_i, chunks[j]) for j in selected) >= 0.5
                        or sentence_coverage(c_i["text"], [chunks[j]["text"] for j in selected]) >= 0.8):
                    continue
                key = (len(gain), rel[i])
                if best is None or key > best[0]:
                    red = max(0.0, (maxcos - cfg.redundancy_soft) / (1 - cfg.redundancy_soft))
                    best = (key, i, gain, red)
            if best is None:
                break
            _, i, gain, red = best
            near_j = min(selected, key=lambda j: _gap(chunks[i], chunks[j]))
            temp_i = max(math.exp(-_gap(chunks[i], chunks[j]) / cfg.temporal_tau)
                         if _gap(chunks[i], chunks[j]) != math.inf else 0.0 for j in selected)
            comp = {"relevance": rel[i], "concept": 0.0, "temporal": temp_i, "redundancy": red}
            selected.append(i)
            words_used += _words(chunks[i])
            picks.append((i, cfg.w_relevance * rel[i], comp, ("covers", sorted(gain)[:3]), None, near_j))
            missing = uncovered()

    n_inadmissible = sum(1 for i in idxs if i not in selected and i not in rejected_ids
                         and rel[i] < cfg.min_relevance)

    # ---- 5. order as taught
    video_rank = {}
    for i in selected:
        v = chunks[i]["video_id"]
        video_rank[v] = max(video_rank.get(v, -1), rel[i])
    ordered = sorted(selected, key=lambda i: (-video_rank[chunks[i]["video_id"]],
                                              chunks[i]["video_id"], chunks[i]["start"]))
    step_no = {i: n for n, i in enumerate(ordered, 1)}

    steps = []
    rel_rank = {i: r for r, i in enumerate(sorted(idxs, key=lambda i: -rel[i]), 1)}
    for pick_n, (i, g, comp, conn_info, conn_j, near_j) in enumerate(picks, 1):
        c = dict(chunks[i])
        c["_idx"] = i
        if i in by_idx:                              # keep retrieval scores
            for k in ("dense_rank", "dense_score", "bm25_rank", "bm25_score",
                      "rrf_score", "rerank_score", "score"):
                if k in by_idx[i]:
                    c[k] = by_idx[i][k]
        role_text = chunk_role(c["text"])
        origin = pool[i]
        reasons = []
        if pick_n == 1:
            role = "core"
            reasons.append(f"anchor: most relevant segment ({source} relevance rank 1)")
        else:
            reasons.append(f"relevance {rel[i]:.2f} ({source}, rank {rel_rank[i]} of {len(idxs)})")
            role = "supporting"
            if conn_info and conn_info[0] == "prerequisite":
                early = conn_info[1]
                terms = ", ".join(f"'{t}'" for t in conn_info[2])
                if early == i:
                    role = "prerequisite"
                    reasons.append(f"first introduces {terms}, used in step {step_no[conn_j]}")
                else:
                    reasons.append(f"builds on {terms} introduced in step {step_no[conn_j]}")
            elif conn_info and conn_info[0] == "example":
                if role_text == "example":
                    role = "example"
                reasons.append(f"example linked to step {step_no[conn_j]} via "
                               + ", ".join(f"'{t}'" for t in conn_info[1]))
            elif conn_info and conn_info[0] == "covers":
                reasons.append("covers " + ", ".join(f"'{t}'" for t in conn_info[1])
                               + " from the question, which no other step covered")
            elif conn_info and conn_info[0] == "shared" and comp["concept"] > 0 and conn_info[1]:
                reasons.append(f"shares concepts with step {step_no[conn_j]}: "
                               + ", ".join(f"'{t}'" for t in conn_info[1]))
            if comp["temporal"] > 0.5:
                if role == "supporting" and origin == "neighbour":
                    role = "continuation"
                gap = _gap(c, chunks[near_j])
                reasons.append(f"{gap:.0f}s from step {step_no[near_j]} in the lecture")
            if comp["redundancy"] > 0:
                reasons.append(f"partially redundant with the path (penalty {comp['redundancy']:.2f})")
        if origin == "prerequisite" and role == "supporting":
            role = "prerequisite"
        if role_text == "example" and role == "supporting":
            role = "example"
        if origin != "retrieved":
            reasons.append(f"added by {origin} expansion (not in the candidate list)")
        steps.append(PathStep(chunk=c, role=role, origin=origin, relevance=rel[i],
                              raw_relevance=raw_rel[i], marginal_score=g,
                              components=comp, pick_order=pick_n, reasons=reasons))
    steps.sort(key=lambda s: step_no[s.chunk["_idx"]])

    edges = []
    for a in range(len(ordered)):
        for b in range(a + 1, len(ordered)):
            w, info = link(ordered[a], ordered[b])
            if w > 0 and info:
                edges.append({"from": a + 1, "to": b + 1, "type": info[0],
                              "weight": round(w, 3)})

    stats = {"pool": len(idxs), "retrieved": len(candidates),
             "expanded_neighbours": n_neigh, "expanded_prerequisites": n_prereq,
             "rejected_redundant": len(rejected), "below_relevance_floor": n_inadmissible,
             "selected": len(steps), "words": words_used}
    return EvidencePath(steps, rejected, edges, stats, cfg.as_dict(), source)
