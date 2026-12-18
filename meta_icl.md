# Synthetic-latent Meta-ICL

## Offline training

```bash
python train_meta_icl.py --out meta_icl_complete_prior --device cpu --steps 1000 --batch-size 16 --seed 2026
```

Training accesses no benchmark files, no ResNet weights and no external network.
    - The script generates 16,000 fresh synthetic task instances (16 per update, 1,000 updates), not 16,000 distinct semantic task families. 
    - Each has 2–5 classes, one of the shared support budgets, and four independently sampled labelled meta-training queries.
    - Three underlying task types: 
        • Linear angular sectors.
        • Gaussian clusters.
        • Non-linear double-angle sectors. 
        Linear refers to the underlying two-dimensional factor space before projection/clipping.
        A randomly generated projection of eight factors, offset, scale and noise maps examples to 512-dimensional nonnegative, unit-normalized vectors; these approximate, but are not fitted to, frozen ResNet embeddings. 
        Class IDs are independently permuted per synthetic task, and support order shuffled.

The small Transformer has two layers, hidden width 128, four heads and 332,293 parameters. 
It uses projected embedding tokens, label embeddings, and a projected scalar query-to-support cosine similarity (centered and scaled across support examples) as a relational cue. 
The query token has its own learned unknown-label embedding. 
It learns a contextual prediction rule via cross-entropy over meta-training queries. 
It is not a hand-coded nearest-prototype classifier, although similarity is an explicit inductive bias. 
No query labels appear in its input. 
Different queries are processed as separate sequences, batched for efficiency; no query-to-query attention or position encoding. 
Hyperparameters: AdamW, lr 0.0003, weight decay 0.01, gradient clipping at 1.0.

## Evaluate on the frozen benchmark

```bash
python benchmark.py --data dataset --learners meta_icl --meta-checkpoint meta_icl_complete_prior/meta_icl.pt \
    --runs 10 --seed 2026 --out results/complete_10runs --device cuda
```

Use the same device, thread count, ResNet resolution and shared protocol as the other runs.
The same single meta-trained checkpoint is used in all 2,500 episodes (50 tasks × five budgets × ten runs); ten runs vary support selection, not offline checkpoint initialization. 
No gradient updates occur during VCI-50 evaluation; the model sees the provided support examples, labels and query only. 
    - Adaptation time includes support encoding and preparation.
    - Inference time includes query encoding and contextual computation. 
Offline meta-training cost is logged separately and excluded from downstream timing, just as external ImageNet pretraining is excluded. 
Context attention is query-dependent, so it is counted as inference rather than a separate precomputation.