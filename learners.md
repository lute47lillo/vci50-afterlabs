# VCI-50 — Stage 2: Learners and test-time adaptation

## Objective

Evaluate how a learner uses a small labelled support set to classify unseen images from a new task. 
Compare different mechanisms of acquiring a task: learning from scratch, fitting a classifier to pretrained features, adapting pretrained representations, retrieving from latent memory, and inferring a concept in context.

## Learners

- `cnn`: 
    • Randomly initialized TinyCNN.
    • 25 full-support Adam updates, learning rate 0.003.
    • Evaluates how well the learner can learn both representations and classification from limited labels.

- `features`:
    • ImageNet-pretrained ResNet18.
    • Freeze encoder; L2-normalize 512-dimensional embeddings; fit L2-regularized logistic regression (C=1, max_iter=500).
    • Evaluate whether existing features are sufficient for learning a new decision boundary.

- `finetune`: 
    • Same ResNet18 checkpoint.
    • Freeze early stages, copy and fine-tune layer4 and a fresh linear head for 10 full-support Adam updates, learning rate 0.0001.
    • Evaluate whether modifying a pretrained representation improves task acquisition beyond frozen-feature methods.

- `retrieval`:
    • Same ResNet18 checkpoint.
    - Average normalized support embeddings within each class, normalize prototypes, classify via cosine similarity.
    • Evaluate whether a new task can be acquired by constructing latent memory without gradient updates.

*NOTE*: The five learners are not equally pretrained or equally parameterized. Sample efficiency here concerns labelled observations from a new task, not the total data used for offline pretraining. Test-time training refers here to supervised task-specific updates (cnn, features, finetune); test-time adaptation is broader and also encompasses retrieval and Meta-ICL (see meta_icl.md). No learner trains on query images or query labels.

## Shared protocol

- Use the existing frozen VCI-50 data: 50 tasks, 2–5 classes per task, exactly 10 held-out query images per task.
- Main budgets: 3, 5, 10, 15, 20, 25, 50, 75, 100 **total** labelled examples. 50 runs (seed 2026 + 1000 × numeric task ID + run index). Same support order and query images across learners. All classes are represented.
- Every model or task-specific state is reset for every budget, task and run. Within a task/run, subsets are nested; the same random initialization seed is reused across budgets for trainable models.
- The runner reads only `dataset/tasks.json`, the public support CSVs, and support/query images. It does not import the generating rules or read `dataset/design/` or `dataset/scoring/`. A hash of public data is saved with each learner's configuration. The actual scoring and aggregation will be implemented separately.

## Computational cost: downstream task-solving latency

Measure wall-clock time in seconds using a monotonic timer. 
Synchronize CUDA or MPS before timing boundaries. 
Record adaptation time, inference time for all ten test images, and their sum. 
Model downloads and one-time pretrained weight loading are excluded; support and query image reading/preprocessing are included. 
Local neural inference uses a batch of ten.
No embedding cache is shared across episodes so encoder costs are counted, even for frozen-feature methods.

| Learner     | Adaptation time                                                              | Inference time                                           |
|-------------|------------------------------------------------------------------------------|----------------------------------------------------------|
| CNN         | Fresh model, support preprocessing, parameter training                       | Query preprocessing and forward pass                     |
| Features    | Support preprocessing/encoding, logistic regression fitting                  | Query preprocessing/encoding and classifier predictions  |
| Fine-tuning | Copy/reset last stage, support preprocessing/frozen trunk, optimizer updates | Query preprocessing/frozen trunk, adapted stage and head |
| Retrieval   | Support preprocessing/encoding and prototype construction                    | Query preprocessing/encoding and cosine similarity       |