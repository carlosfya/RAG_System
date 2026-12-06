# RAG, visualised

**An interactive Retrieval-Augmented Generation system that shows every step between a question and its answer —
vector embeddings, hybrid lexical + semantic retrieval, cross-encoder reranking and a rigorous retrieval evaluation —
running entirely in the browser.**

🔗 **Live demo:** https://carlosfya.github.io/RAG_System/

![Playground](docs/playground.png)

---

## What it does

![Animated walkthrough — the query in a 3-D map of the corpus](docs/walkthrough-3d.png)

| | |
|---|---|
| 🎬 **Animated walkthrough** | A 19-scene, ~5-minute animated explainer (English / Spanish) that follows *your* query from start to finish, built from the real intermediate numbers: tokenisation and stop-words, the inverted index lighting up all 5,183 documents, IDF and every factor of BM25 on the top document, real WordPiece tokens, the 12-layer transformer, the 384-d vector, a rotating 3-D PCA map of the corpus with the query placed exactly, cosine similarity as an angle and as a running dot product, min-max fusion, the cross-encoder's logits, the β-blend reordering, the prompt sent to the LLM, and nDCG / Recall / MRR computed step by step. Play, pause, scrub, change speed; it is meant for someone who has never heard of RAG. |
| 🔎 **Playground** | Type a scientific claim (or pick one of the 300 SciFact test queries) and follow it through the pipeline: its BM25 terms weighted by IDF, its 384-d embedding as a heatmap, the top-10 of each retriever side by side, how rank fusion blends them, and a slope chart of how the cross-encoder reorders the candidates. Ground-truth relevant documents are marked ✓. |
| 🗺️ **Embedding space** | All 5,183 abstracts projected to 2-D with UMAP and labelled by topic (k-means + c-TF-IDF). The live query is placed among its nearest neighbours, with lines to the documents it retrieved. Zoom, pan, hover. |
| 📊 **Evaluation dashboard** | 12 retrieval pipelines scored on 300 held-out queries with Recall@k, MRR@10, nDCG@10, MAP and Precision: a sortable leaderboard, Recall@k curves, dev-vs-test sweeps of the fusion weight α and the reranker blend β, a rerank-depth sweep, and a per-query scatter of reranking gains (click any dot to replay that query). |
| ✍️ **Generation (optional)** | With your own API key, Claude or Gemini answers from the top-5 passages. Claude uses native citations that link each claim back to its source; Gemini is asked to cite the numbered passages as [n], and the model list is read live from the Gemini API for your key. The walkthrough's final scene shows the same real answer. |

Nothing runs on a server: the embedding model and the reranker are executed client-side with
[transformers.js](https://github.com/huggingface/transformers.js) (ONNX Runtime Web) in a Web Worker,
so the project is a static site hosted for free on GitHub Pages.

## Results (BEIR SciFact, 300 test queries)

<!-- RESULTS:START -->
| Pipeline | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | MAP@100 |
|---|---:|---:|---:|---:|---:|
| Hybrid convex → CE blend β=0.4 | **0.731** | **0.697** | **0.856** | **0.972** | **0.691** |
| Hybrid · convex α=0.8 | 0.728 | 0.692 | **0.856** | **0.972** | 0.688 |
| Dense → CE blend β=0.4 | 0.720 | 0.687 | 0.846 | 0.943 | 0.679 |
| Hybrid RRF → CE blend β=0.4 | 0.718 | 0.685 | 0.844 | 0.965 | 0.678 |
| Dense · bge-small int8 | 0.709 | 0.677 | 0.830 | 0.943 | 0.671 |
| Dense · bge-small | 0.706 | 0.672 | 0.830 | 0.943 | 0.667 |
| Dense → cross-encoder | 0.703 | 0.669 | 0.828 | 0.943 | 0.664 |
| Hybrid → cross-encoder | 0.699 | 0.664 | 0.837 | **0.972** | 0.657 |
| Hybrid · RRF | 0.695 | 0.658 | 0.824 | 0.965 | 0.656 |
| BM25 → cross-encoder | 0.675 | 0.646 | 0.790 | 0.876 | 0.636 |
| BM25 | 0.660 | 0.627 | 0.778 | 0.876 | 0.623 |
| Dense · MiniLM-L6 | 0.653 | 0.611 | 0.790 | 0.935 | 0.611 |

First stage retrieves 100 candidates; rerankers rescore the top 20. int8 vectors: 8.0 MB → 2.0 MB.
<!-- RESULTS:END -->

![Evaluation dashboard](docs/evaluation.png)

![Animated walkthrough — BM25 scored by hand on the top document](docs/walkthrough-bm25.png)

Hyper-parameters (fusion weight α, reranker blend β) are tuned on a **dev split of 200 SciFact training claims** and
only then measured on the 300 test claims.

Key take-aways — some of them not what the usual RAG tutorial promises:

- **Hybrid search is the biggest win.** A min-max convex combination (α = 0.8 towards dense) lifts nDCG@10 from 0.660
  (BM25) and 0.706 (dense) to 0.728, and pushes Recall@100 to 0.972. Plain RRF (0.695) does *worse* than dense alone here,
  because BM25 is much weaker than bge-small on this corpus and RRF weights them equally.
- **A reranker is not automatically an improvement.** The popular `ms-marco-MiniLM-L-6-v2` cross-encoder, trained on web
  search, *lowers* nDCG@10 on top of every strong first stage (hybrid: 0.728 → 0.699). It only helps BM25.
  Other browser-sized rerankers (MiniLM-L-12, mxbai-rerank-xsmall) behaved the same in a pilot.
- **Blending fixes it.** Scoring the top 20 with β·CE + (1−β)·first-stage (β = 0.4 tuned on dev) never falls below the
  baseline and gives the best system overall (0.731 nDCG@10, 0.697 MRR@10) — a small but consistent gain, at the price
  of 20 transformer passes per query.
- **More rerank depth hurts a pure cross-encoder** (0.714 at depth 5 → 0.690 at 50) but not the blend.
- **The embedding model matters more than the index.** bge-small beats all-MiniLM-L6 by 5 nDCG points at the same size;
  int8 quantisation shrinks the vectors 4× with no measurable loss.

## Architecture

```
            OFFLINE · Python (pipeline/)                         ONLINE · browser (web/)
┌───────────────────────────────────────────┐      ┌──────────────────────────────────────────────┐
│ SciFact corpus + qrels (BEIR)             │      │ query ──► bge-small (q8, Web Worker)         │
│   │                                       │      │   │            │                             │
│   ├─► bge-small-en-v1.5 embeddings ─► int8├─────►│   │            └─► inner product over int8   │
│   ├─► MiniLM-L6 embeddings (baseline)     │      │   └─► BM25 (index built on page load)        │
│   ├─► BM25 · RRF · convex (α tuned on dev)│      │            └──► RRF / convex fusion          │
│   ├─► cross-encoder blend (β tuned on dev)│      │                  └─► MiniLM cross-encoder    │
│   ├─► Recall@k · MRR · nDCG · MAP ────────├─────►│                        └─► top-k ─► Claude   │
│   └─► UMAP + k-means + c-TF-IDF ──────────├─────►│ embedding map · evaluation dashboard         │
└───────────────────────────────────────────┘      └──────────────────────────────────────────────┘
```

**Retrieval parity.** The browser re-implements the tokenizer, BM25 and fusion in TypeScript. Vitest parity tests
(`web/src/lib/parity.test.ts`) check them against fixtures exported by the Python pipeline on the real corpus, so the
offline evaluation numbers describe exactly what the playground does.

| Component | Choice | Why |
|---|---|---|
| Corpus | [BEIR SciFact](https://github.com/beir-cellar/beir) — 5,183 abstracts, 300 test claims, expert qrels | Small enough for the browser, real relevance judgements for honest evaluation |
| Embeddings | `BAAI/bge-small-en-v1.5` (384-d, CLS pooling, query instruction) | Strong quality/size trade-off; ONNX build available for transformers.js |
| Baseline embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Popular default, to show why the model choice matters |
| Lexical | BM25 (k1 = 0.9, b = 0.4, Lucene IDF) | Anserini defaults on BEIR |
| Fusion | Min-max convex combination (α tuned on dev) and Reciprocal Rank Fusion (k = 60) | RRF needs no tuning; the α-sweep shows what tuning buys |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2`, blended with the first-stage score (β tuned on dev) | 22M params — small enough to score 20 pairs in a browser |
| Vector store | Exact inner product over int8 vectors with per-vector scales | 5k vectors need no ANN index; quantisation cuts download 4× |
| Projection | UMAP (cosine, 15 neighbours) + k-means (16) + c-TF-IDF labels | Readable topical map |
| Generation | Claude via `@anthropic-ai/sdk`, documents with citations enabled | Grounded answers whose claims link to retrieved passages |

## Repository layout

```
pipeline/            offline indexing + evaluation (Python)
  build.py           end-to-end: embed, retrieve, rerank, evaluate, project, export
  pca3d.py           3-D PCA of the embeddings for the walkthrough (query projected exactly in the browser)
  export_attention_model.py  re-exports bge-small to ONNX with its attention weights as an extra output,
                     so the walkthrough draws the model's real attention for each query
  rag/               tokenizer, BM25, fusion, metrics (mirrored in TypeScript)
  tests/             pytest unit tests
web/                 React + TypeScript + Vite single-page app
  public/data/       artefacts produced by build.py (corpus, int8 vectors, map, eval results)
  public/models/     the self-hosted int8 embedder with attention outputs (34 MB, cached by the browser)
  src/lib/           browser retrieval engine, model worker client, Claude / Gemini generation
  src/components/    playground, embedding map, evaluation dashboard, charts
  src/explainer/     animated walkthrough: scene engine (SVG + canvas) and 19 query-driven scenes
.github/workflows/   CI (tests + build) and GitHub Pages deployment
```

## Running it locally

```bash
cd web
npm install
npm run dev          # http://localhost:5173/RAG_System/
npm test             # parity + unit tests
```

Rebuilding the data (≈45 min on a laptop CPU; results are cached in `pipeline/.cache/`):

```bash
cd pipeline
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python build.py
python -m pytest -q tests
```

## Deployment

Pushing to `main` runs `.github/workflows/deploy.yml`, which tests, builds and publishes `web/dist` to GitHub Pages
(Settings → Pages → Source: **GitHub Actions**). The site is served from `/RAG_System/`; set `BASE=/` when building for
another host.

## Credits & licences

- Data: [SciFact](https://github.com/allenai/scifact) (Wadden et al., 2020), CC BY-NC 2.0, via the BEIR benchmark.
- Models: [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5),
  [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
  [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) and their
  [Xenova](https://huggingface.co/Xenova) ONNX ports.
- Code: MIT.
