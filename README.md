# VCI-50

A compositional, procedurally generated visual classification benchmark.
It measures sample efficiency by comparing how well any learner (feature extraction and classification, fine-tuning, in-context learning, or another approach) predicts unseen labels given limited labelled examples. 
Few-shot learning is the evaluation setting, not a restriction on the method. 
See `summary.md` for the final 50 task definitions, selection criteria, class meanings, controls and references.
See `learners.md` for the esummary and explanation of all benchmarked learners
See `analysis.md` for the analysis of final results and figure creation.
See `meta_icl.md` for the explicit explanation of Meta In-context learning method.

## Run

Python 3.10+ recommended. 
Install dependencies, generate a fresh dataset (the delivered `dataset/` is already generated), run additional audits, and train the CNN:

```bash
pip install -r requirements.txt
python generate.py --out dataset --seed 2026
python audit.py --data dataset
```

## Structure

- `primitives.py`: ten reusable procedural scene samplers, visual primitives, shared renderer.
- `rules.py`: candidate classification program templates, reusable functions, seeded stratified task selection.
- `generate.py`: image generation, label mapping, split allocation, automated consistency checks, contact sheets.
- `audit.py`: manifest check, single-corner-pixel shortcut probe, coarse content similarity diagnostics.

- `metrics.py`: offline scoring, per-task/run results, task-level bootstrap uncertainty, learner comparisons and CSV exports.
- `figures.py`: reads scored tables only; creates three comparative figures.
- `requirements_analysis.txt`: analysis dependencies (NumPy and Matplotlib).

- `dataset/tasks.json`: learner-facing manifest (IDs, neutral labels, number of examples).
- `dataset/tasks/Txx/support.csv`, `support/`, `query/`: learner-facing image/label data. Query images have no labels in this directory.
- `dataset/scoring/labels.csv`: private query ground truth, used only after predictions.
- `dataset/design/`: private rules, semantic labels, raw scene metadata, audits and support-only contact sheets. Do not feed this to any evaluated learner.

- `results/`:  raw predictions, episode support indices, per-task scores.
- `analysis/`: aggregate curves (total and per-class), configuration, PNG plots.