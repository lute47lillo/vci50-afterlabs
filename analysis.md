# Analysis and Figures

## Run

```bash
pip install -r requirements_analysis.txt

# Score after all learners have completed.
python metrics.py --data data --results results/complete_50runs --out analysis/complete_50runs --learners cnn features finetune retrieval meta_icl

# Generate all three figures; heatmap uses the largest evaluated budget by default.
python figures.py --analysis stage2_analysis
```

## Methodology and metrics

An episode is one learner, one task, one labelled-sample budget and one run, followed by prediction of the same ten test images. 
The default experiment comprises 50 tasks × 9 budgets × 50 runs episodes per learner.
Every episode is checked against the exact shared protocol, including the dataset hash, support order, labels, seed, class vocabulary and query order. 
Each selected learner must have all expected raw JSON episodes, without extras.
    - Missing/invalid runs raise an error; no tasks are dropped. 
    - Ground truth is read only in this post-processing script. 
    - Null predictions are counted as wrong, not discarded.

1. **Accuracy (ACC)**: correct predictions divided by ten. Average runs within each task first, then macro-average equally across the 50 tasks. This measures generalization to unseen images, not training accuracy.
2. **Chance-normalized accuracy (NACC)**: `(ACC - 1/C) / (1 - 1/C)` with C the task's number of classes. Compute separately for each task/episode before averaging. Zero is uniform chance, one is perfect, and negative values mean below chance. This controls for class count, not all other differences in difficulty. Raw accuracy remains the primary result.
3. **Area under the learning curve (AULC)**: normalized trapezoidal area over the actual total sample budgets, computed for each task's run-averaged curve. `sum((N[i+1]-N[i])*(A[i]+A[i+1])/2)/(Nmax-Nmin)`. Larger is better. Unequal spacing (20 to 23 vs. 15 to 20) is respected. The range is only the tested interval (5–23 by default), not 0–100 examples. Report raw AULC and optional normalized AULC. AULC captures performance over the whole low-data range; it does not explicitly prioritize the smallest budget, so inspect the learning curves as well.
4. **Task-solving time**: `adaptation_s + inference_s` in wall-clock seconds per episode. The first is support processing and task-specific adaptation, the second is the cost of predicting all ten test images. Mean inference time divided by ten gives amortized time per query, not single-image latency for batched models. Feature extraction and preprocessing are included by the runner. Pretraining, model downloads and one-time model loading are excluded. Compare local methods on the same hardware and software settings. The overall timing summary takes the arithmetic mean across the tested budgets, tasks and runs (each tested budget weighted equally); per-budget timings are also available. Raw episode data allows medians or tail latency later if needed.

## Output

```text
analysis/complete_50runs/
├── analysis_config.json    # data hashes, learner configs, seeds and budgets
├── scored_predictions.csv # each prediction, true label, correctness, invalid flag
├── per_episode.csv         # ACC, NACC, chance, invalid count and timings per episode
├── per_task.csv            # run averages for every task/budget/learner
├── learning_curve.csv      # 50-task means and bootstrap intervals at each budget
├── per_family.csv          # family means for every budget
├── task_aulc.csv           # per-task AULC and mean timings across budgets
├── learner_summary.csv     # aggregate AULC and timing breakdown with intervals
└── paired_aulc.csv         # pairwise differences and paired intervals
```