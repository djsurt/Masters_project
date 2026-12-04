# Project context for agents

Master's project (student: Dhananjay Surti; advisor: Prof. Fabio Di Troia). It reproduces and critiques
the anchor paper (`papers/AnchorPaper.pdf`, Ananbeh & Alnozami 2026): a feature-token Transformer for Linux
malware detection on a Kaggle process-feature dataset (`data/Malware dataset.csv`).

**Research question (advisor's framing):** how much of the reported performance survives leakage-free
evaluation, and does the architecture matter once it does?

**Read `docs/RESEARCH_LOG.md` first** (its "Advisor's list" table is the current work plan). It has the dated history of what was run, the findings so far,
open questions, and next steps. Update it whenever you run an experiment or reach a conclusion.

## Dataset facts that matter
- 100,000 rows = 100 programs (`hash` column, some are APK names) × 1,000 rows each, `millisecond` 0–999.
  One label per program, 50 malware / 50 benign. Rows within a program are a time series, highly correlated.
- Rows of the same program are near-duplicates, so any split that puts one program in both train and test
  leaks. The program is the real unit of evaluation.
- Column names do not match the values (see `scripts/column_audit.py`). `static_prio` is a monotonic counter
  (14k–31k). The real priorities (112/114/120) sit in `shared_vm` = `end_data` = `maj_flt`. `lock` = 0xBF000000
  (32-bit ARM TASK_SIZE). 11 of 32 non-time columns are constant. Do not interpret features by name.
- Counter-like columns (`static_prio`, `nvcsw`, `utime`, `vm_truncate_count`, `map_count`, ...) rise together
  across programs and order the classes into batches. They most likely encode recording order, not behaviour.

## Code map
- `malware_detection/pytorch/data.py` `prepare_data`: shared by the PyTorch Transformer and all baselines.
  Splits: `row` (leaky, paper-style), `hash` (program-disjoint), `temporal` (within-program, by time).
  `--split-file` reuses a saved `split.csv` exactly. The TensorFlow pipeline has only `row`/`hash`.
- `malware_detection/baselines/`: RF, GB, SVM, `knn` (1-NN leakage probe, not a paper baseline), CNN, LSTM.
- `scripts/grouped_cv.py`: 5-fold program-disjoint CV, every program tested once per repeat.
- `scripts/nearest_neighbor_distance.py`, `scripts/shortcut_analysis.py`, `scripts/plot_leakage_figures.py`.
- `android_baseline/`: separate, larger Android PCB dataset (4,222 apps), LightGBM baseline; design spec for
  training the Transformer there is in `docs/superpowers/specs/`.

## Paper
- The student writes the paper (`paper/main.tex`, LaTeX for Overleaf). Do not write or rewrite its prose
  unless asked; supply facts, check numbers and claims, and comment.
- `paper/FACTS.md` holds every number with its source and how strongly it can be stated. Update it whenever
  an experiment finishes.

## Conventions
- Use `.venv/bin/python`. Run tests with `.venv/bin/python -m unittest discover -s tests -t .`
  (TensorFlow tests need the TF environment).
- Experiment outputs go to `runs/` (git-ignored, like `runpod-results/`). Commit scripts, docs, figures and
  small summaries, not run folders. CLIs refuse to overwrite an existing output folder.
- Classical models and the Transformer at this data size run on CPU in about a minute per run; use RunPod
  only for bulk neural runs. The student is cost-conscious about RunPod.
- Report results per program (majority vote) as well as per row, and say how many programs a number rests on.
- Work on a branch, not `main`; commit only when asked.
- Explain each new experiment (method, limits, cost) and wait for the student's go-ahead before running it.
