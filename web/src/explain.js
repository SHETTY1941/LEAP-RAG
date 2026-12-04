// What every number in the comparison panel means: plain words for students,
// exact formulas (as implemented) for developers and reviewers.

export const PLAIN_MEASURES = {
  relevance: "How well, on average, this method's passages answer your question. 1 means as good as the best passage any of the four methods found.",
  best_relevance: "How good this method's single best passage is, on the same scale.",
  relevant_passages: "How many of its passages are close to the best one (within 5 points of the reranker's score).",
  coverage: "How many of the important words in your question appear in the passages it found.",
  redundancy: "How much the passages repeat each other. Lower is better: repeated passages waste space.",
  teaching_order: "Whether the passages follow the order the lecturer taught them in. 1 means fully in order.",
  connectivity: "Whether the passages talk about the same concepts, so they form one connected explanation.",
};

export function simpleMarkdown(s) {
  return `
**How each method chose its passages**

- **Dense RAG** turns your question and every part of the lecture into "meaning vectors" and takes the ${s.k} parts whose meaning is closest. It finds answers worded differently from your question, but can miss exact technical terms.
- **BM25** is keyword search: it scores parts that contain the words of your question, and rarer words count more. It is strong on exact terms like "2NF", weak on different wording.
- **Hybrid RAG** combines both lists (a part ranked high by either method moves up), then a **reranker** model reads your question and each part together and reorders them by how well they answer it.
- **LEAP-RAG** starts from hybrid's best parts, then also looks at where the concepts in them were **first taught** (prerequisites) and at the neighbouring parts. It scores every candidate on four things - relevance, link to the other chosen parts, closeness in the lecture, and repetition - picks the best path step by step, and puts it **in the order the lecturer taught it**.

**What each measure means**

- **Relative relevance:** ${PLAIN_MEASURES.relevance}
- **Relevant passages:** ${PLAIN_MEASURES.relevant_passages}
- **Question coverage:** ${PLAIN_MEASURES.coverage}
- **Redundancy:** ${PLAIN_MEASURES.redundancy}
- **Teaching order:** ${PLAIN_MEASURES.teaching_order}
- **Concept links:** ${PLAIN_MEASURES.connectivity}

**Can I trust the answer?**

- The line **"Lecture evidence for this question"** tells you how strongly the lecture covers your question. If it says *weak*, the lecture only touches on it - read the answer with care.
- The relevance numbers are **estimates by a model**, not a guarantee. The surest check is to **click a timestamp** and watch what the lecturer actually says there.
- Accuracy measured against known correct answers is on the **📊 Evaluation results** page.
`;
}

export function formulaMarkdown(s) {
  const L = s.leap || {};
  return `
**Retrieval: how each method ranks the lecture's chunks** (top $k = ${s.k}$)

*Dense RAG* - embeddings from \`${s.embed_model || "the index's model"}\`, normalised, searched by inner product (FAISS), which equals cosine similarity:

$$\\cos(q,d)=\\frac{\\mathbf{q}\\cdot\\mathbf{d}}{\\lVert\\mathbf{q}\\rVert\\,\\lVert\\mathbf{d}\\rVert}$$

*BM25* - Okapi BM25 with $k_1=${s.bm25_k1}$, $b=${s.bm25_b}$:

$$\\mathrm{BM25}(q,d)=\\sum_{t\\in q}\\mathrm{IDF}(t)\\,\\frac{f(t,d)\\,(k_1+1)}{f(t,d)+k_1\\left(1-b+b\\,\\frac{|d|}{\\mathrm{avgdl}}\\right)}$$

*Hybrid RAG* - the top ${s.candidates} of each list fused by Reciprocal Rank Fusion ($k=${s.rrf_k}$), then reranked by the cross-encoder \`${s.reranker}\`, which scores each pair as $s(q,d)$:

$$\\mathrm{RRF}(d)=\\sum_{r\\in\\{\\text{dense},\\,\\text{BM25}\\}}\\frac{1}{k+\\mathrm{rank}_r(d)}$$

*LEAP-RAG* - the hybrid candidates plus neighbours and first-introduction prerequisites, chosen greedily by the marginal gain

$$g(i\\mid S)=${L.w_rel}\\,r_i+${L.w_con}\\,C(i,S)+${L.w_tmp}\\,T(i,S)-${L.w_red}\\,R(i,S)$$

with $T(i,S)=\\max_{j\\in S}e^{-\\mathrm{gap}(i,j)/${L.tau}}$ (seconds), $C$ the strongest concept link (shared terms, prerequisite 1.0, example 0.8) and $R$ the repetition penalty. A candidate needs $r_i\\ge${L.min_relevance}$ (or a link to a strongly relevant step); selection stops at ${L.max_segments} passages or when $g<${L.min_gain}$; the path is then ordered by lecture time.

**Measures in the table** - all four methods are measured with the same formulas

*Relative relevance* of passage $d$, with $s_{\\max}$ the best cross-encoder score among all passages of all four methods${s.top_logit != null ? ` (here $s_{\\max}=${s.top_logit}$)` : ""}:

$$r_d=\\min\\!\\left(1,\\ \\max\\!\\left(0,\\ \\frac{s(q,d)-(s_{\\max}-${s.ce_span})}{${s.ce_span}}\\right)\\right)$$

The row shows the mean of $r_d$; **best passage** is $\\max r_d$; **relevant passages** counts $r_d\\ge 0.5$.

*Question coverage* - $T(\\cdot)$ = content words without stopwords:

$$\\mathrm{coverage}=\\frac{|T(q)\\cap T(E)|}{|T(q)|}$$

*Redundancy* - $\\mathrm{cov}(d_i,\\cdot)$ is the share of $d_i$'s words in sentences whose word overlap (Jaccard) with an earlier passage's sentence is at least 0.6:

$$\\mathrm{redundancy}=\\frac{1}{n}\\sum_{i=2}^{n}\\mathrm{cov}\\big(d_i,\\{d_1,\\dots,d_{i-1}\\}\\big)$$

*Teaching order* - the share of consecutive passage pairs (same lecture) with $\\mathrm{start}_{i+1}\\ge\\mathrm{start}_i$.

*Concept links* - the share of passages that share at least one concept term with another passage.

*Evidence strength* - from $s_{\\max}$: strong if $\\ge 2$, moderate if $\\ge -1$, otherwise weak; the system answers only when $s_{\\max}\\ge${s.gate}$ (the evidence gate).

Code: \`live_compare.py\`, \`retrieval.py\`, \`leap_path.py\`, \`stage9_evaluate.py\`.
`;
}
