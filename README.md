# TA — Multimodal Fact-Checking with Naive RAG vs. Adapted CoRAG

Final-project (Tugas Akhir) code for verifying **Indonesian multimodal claims**
(text + claim image + evidence image) against a retrieved evidence corpus, using
a local LLM (Qwen 3.5 35B via Ollama). The project compares two verification
strategies:

- **Naive RAG** — a single retrieval step feeds evidence to a veracity LLM.
- **Adapted CoRAG** (Chain-of-RAG) — an iterative loop that generates a question,
  retrieves + answers it, decides whether more information is needed, and asks
  follow-up questions before making a final verdict. An ablation variant also
  scores per-turn stance and confidence.

Each claim is labelled `Supported` / `Refuted` / `Not Enough Information`
(and a `binary_label` for the Supported/Refuted evaluation).

---

## Repository layout

```
TA/
├── src/                  # Pipeline + shared library (run these from the repo root)
│   ├── llm_factory.py        # Ollama LLM/vision handlers (active backend)
│   ├── prompt_template.py    # All prompt builders
│   ├── cache_manager.py      # Image-caption caching
│   ├── util.py               # Evidence parsing, image-path resolution, scenario config
│   ├── vector_store.py       # Chroma vector store (multilingual-e5-large-instruct)
│   ├── captioning.py         # Pre-compute claim/evidence captions into the cache
│   ├── naive.py              # Batch Naive RAG   -> data/naive/...
│   ├── corag.py              # Batch CoRAG       -> data/corag/...
│   ├── corag_ablation.py     # Batch CoRAG + stance + step-length ablation -> data/corag_ablation/...
│   ├── naive_interactive.py  # Interactive Naive demo (lookup-by-ID / manual entry)
│   └── corag_interactive.py  # Interactive CoRAG demo (lookup-by-ID / manual entry)
├── analysis/             # Evaluation, statistics, and data-prep scripts
│   ├── retrieval_eval.py     # Retrieval benchmark (MRR/F1/recall) over chunk sizes
│   ├── reliability_analysis.py  # Bootstrap CI, McNemar's test, Cohen's h
│   ├── analyze_variance.py   # "Flickering" (unstable) predictions across runs
│   ├── token_count.py        # Measure prompt/context token length via Ollama
│   ├── label_confidence_test.py # Reference: extract label confidence from logprobs
│   ├── filter_banned_ids.py  # Filter cached IDs by banned keywords
│   └── data_quality_filter.py # LLM filter: drop fact-checker articles from raw data
├── notebooks/            # Exploratory / results notebooks (.ipynb)
├── scripts/              # Shell runners + HPC (SLURM/Ollama) helpers
├── results/              # Generated figures, HTML dumps, prediction CSVs (git-ignored)
├── data/                 # Inputs (dev_set.csv, test_set.csv) + generated run outputs
├── docs/                 # Notes (catatan.txt)
└── MTEB/                 # Embedding-model reference tables
```

> **Run everything from the repository root.** Scripts use paths relative to the
> current working directory (e.g. `data/dev_set.csv`) and import sibling modules
> from their own folder, so invoke them as `python src/corag.py ...`, not by
> `cd`-ing into `src/`.

---

## Setup

1. **Python environment** (Python 3.12):

   ```bash
   pip install -r requirements.txt
   ```

2. **Ollama** — serve the model the pipeline expects. `src/llm_factory.py` is
   configured for `qwen3.5:35b` on port **11435**:

   ```bash
   ollama serve                 # (see scripts/ollama.sh for the HPC setup)
   ollama run qwen3.5:35b
   ```

   To change the model/port, edit the config block at the top of
   [src/llm_factory.py](src/llm_factory.py).

3. **Vector store** — the pipelines load a persisted Chroma DB
   (`vector_store_chroma_1000_final/` by default; see
   [src/vector_store.py](src/vector_store.py)) built with the
   `intfloat/multilingual-e5-large-instruct` embedding model. The store and the
   HuggingFace cache (`hf_cache/`) are git-ignored and must be present locally.

4. **Data** — place `dev_set.csv` and `test_set.csv` under `data/`, and the
   claim/evidence images under `data/images/`. The image root defaults to the
   absolute server path `/home/fdharma/TA/data/images` (so the existing caption
   caches, keyed by that path, keep hitting). Override it when running elsewhere:

   ```bash
   export TA_IMAGE_DIR=/path/to/data/images
   ```

5. **`.env`** (optional) — created if your backend needs credentials; it is
   git-ignored.

---

## Running the pipelines

All commands are run from the repo root.

**Batch Naive RAG** (writes to `data/naive/<model>/<dataset>/<run>/`):

```bash
python src/naive.py --data data/dev_set.csv --model_name "Qwen 3.5 35B Ollama" --run_name run-1 --is_content True
```

**Batch CoRAG** (writes to `data/corag/...`):

```bash
python src/corag.py --data data/dev_set.csv --model_name "Qwen 3.5 35B Ollama" --run_name run-1 --is_content True --no_of_steps 6
```

**CoRAG ablation** (per-turn stance + step-length ablation, writes to `data/corag_ablation/...`):

```bash
python src/corag_ablation.py --data data/dev_set.csv --model_name "Qwen 3.5 35B Ollama" --run_name run-1 --mode ablation --no_of_steps 5
```

**Interactive demos** (look up a claim by ID, or enter one manually):

```bash
python src/naive_interactive.py
python src/corag_interactive.py
```

**Convenience runners** (loop over dev + test sets):

```bash
bash scripts/run_naive.sh
bash scripts/run_corag.sh
bash scripts/run_ablation.sh
bash scripts/run_all.sh      # naive + ablation end-to-end
```

### Retrieval scenarios

`get_scenario_config` in [src/util.py](src/util.py) defines three configurations:

| Scenario | Claim caption | Retrieval mode | Evidence caption |
|:--------:|:-------------:|:--------------:|:----------------:|
| 1 | yes | text-only  | yes |
| 2 | yes | multimodal | yes |
| 3 | yes | parallel   | yes |

Each pipeline writes a results CSV plus one JSON artifact per claim (full QA
trace, retrieved evidence, prompts, and — for the ablation — stance/confidence).

---

## Analysis

```bash
python analysis/retrieval_eval.py        # MRR/F1/recall vs chunk size -> results/*.png
python analysis/reliability_analysis.py  # CoRAG vs Naive significance tests
python analysis/analyze_variance.py       # find claims whose prediction flips across runs
python analysis/token_count.py            # context length of a sample prompt
```

`reliability_analysis.py` reads `results/corag_dynamic_test_predictions.csv` and
`results/naive_scenario1_test_predictions.csv`.

---

## Notes

- **Generated data is not tracked.** Per-run outputs (`data/corag`, `data/naive`,
  `data/corag_ablation`, caption caches), the `error_analysis_both_wrong/`
  export from `notebooks/test_set.ipynb` (claims both pipelines got wrong),
  figures (`*.png`, `*.html`), and prediction CSVs are git-ignored; only the
  input CSVs under `data/` are tracked.
- Importing `src/util.py` eagerly loads the datasets and constructs a vision
  handler (which connects to Ollama), so importing it requires Ollama to be
  reachable.
